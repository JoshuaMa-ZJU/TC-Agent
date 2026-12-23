"""Data retrieval, temporal alignment, and multimodal case construction."""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any
from io import BytesIO

import numpy as np
from PIL import Image

from .api_downloader import DownloadRequest, ExternalDataDownloader
from .geo import BASIN_BOUNDS, normalize_lon_360
from .time_utils import parse_time, to_time_key

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = Path(os.getenv("TC_AGENT_DATA_ROOT", str(PACKAGE_ROOT / "data")))
DEFAULT_AGENT_ROOT = Path(os.getenv("TC_AGENT_ROOT", str(PACKAGE_ROOT / "artifacts")))
DEFAULT_CATALOG = Path(os.getenv("TC_AGENT_CATALOG", str(DEFAULT_AGENT_ROOT / "data_catalog.jsonl")))
DEFAULT_DOWNLOADED_CATALOG = Path(
    os.getenv("TC_AGENT_DOWNLOADED_CATALOG", str(DEFAULT_AGENT_ROOT / "cache" / "downloaded_catalog.jsonl"))
)
BASINS = ["EP", "NA", "NI", "SI", "SP", "WP"]
GPH_LEVELS_HPA = [1000, 850, 700, 500, 300, 200]


@dataclass(frozen=True)
class CatalogRow:
    time_key: str
    basin: str
    paths: dict[str, str]

    @property
    def dt(self) -> datetime:
        return parse_time(self.time_key)


TRAIN_START = datetime(2019, 1, 1)
TRAIN_END = datetime(2023, 6, 23)  # Exclusive
TEST_START = datetime(2023, 7, 1)
TEST_END = datetime(2026, 3, 31)


def training_time(value: str, *, interval_hours: int | None = None) -> bool:
    dt = parse_time(value)
    if not TRAIN_START <= dt < TRAIN_END:
        return False
    return interval_hours is None or (
        dt.hour % interval_hours == 0 and dt.minute == 0 and dt.second == 0
    )


def case_id(row: CatalogRow) -> str:
    return f"{row.basin}:{to_time_key(row.time_key)}"


def split_training_rows(rows, args):
    """Assign validation membership before task filters, shuffling or subsampling."""
    if not 0 <= args.eval_fraction < 1:
        raise ValueError("--eval-fraction must be in [0, 1)")
    groups = {"train": {}, "test": {}}
    with Path(args.catalog).open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            item = json.loads(line)
            dt = parse_time(item["time_key"])
            if TRAIN_START <= dt < TRAIN_END:
                group = groups["train"]
            elif TEST_START <= dt < TEST_END:
                group = groups["test"]
            else:
                continue
            key = f"{item['basin']}:{to_time_key(dt)}"
            if key in group:
                raise ValueError(f"Duplicate case: {key}")
            group[key] = item["label"]

    def storm_ids(group):
        ids = set()
        for key, path in group.items():
            label = load_label(remap_data_path(path))
            sids = label["tc_sids"]
            if len(sids) != label["tc_count"] or any(
                str(x).strip().lower() in {"", "none", "nan"} for x in sids
            ):
                raise ValueError(f"Missing storm identifiers for {key}")
            ids.update(str(x).strip() for x in sids)
        return ids

    if groups["test"]:
        overlap = storm_ids(groups["train"]) & storm_ids(groups["test"])
        if overlap:
            raise ValueError(f"Training and test periods share {len(overlap)} storm IDs")

    keys = sorted(groups["train"])
    if args.validation_manifest:
        saved = json.loads(Path(args.validation_manifest).read_text(encoding="utf-8"))
        valid = set(saved["validation"])
        if not valid.issubset(keys) or set(saved["train"]) != set(keys) - valid:
            raise ValueError("Split manifest does not match training catalog")
    else:
        size = round(len(keys) * args.eval_fraction)
        if args.eval_fraction and not size:
            raise ValueError("Catalog too small for holdout. Use --eval-fraction 0 for pre-split data.")
        valid = set(random.Random(args.split_seed).sample(keys, size))
    train = set(keys) - valid
    if any(case_id(row) not in groups["train"] for row in rows):
        raise ValueError("Non-training case supplied to trainer")
    training = [row for row in rows if case_id(row) in train]
    if not training:
        raise ValueError("No training cases available")
    manifest = {"train": sorted(train), "validation": sorted(valid),
                "split_seed": saved.get("split_seed") if args.validation_manifest else args.split_seed,
                "test_sid_check": bool(groups["test"])}
    output = Path(args.output_dir) / "split_manifest.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not args.validation_manifest or output.resolve() != Path(args.validation_manifest).resolve():
        output.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    args.eval_fraction = len(valid) / len(keys)
    return training, [row for row in rows if case_id(row) in valid]


class DataAgent:
    def __init__(self, catalog_path: str | Path = DEFAULT_CATALOG, history_hours: int = 24, *, training: bool = False):
        self.training = training
        self.catalog_path = Path(catalog_path)
        self.history_hours = history_hours
        self.rows: list[CatalogRow] = []
        self.by_key: dict[tuple[str, str], CatalogRow] = {}
        self.by_basin: dict[str, list[CatalogRow]] = {b: [] for b in BASINS}
        self._load_catalog()

    def _load_catalog(self) -> None:
        if not self.catalog_path.exists():
            raise FileNotFoundError(f"Missing data catalog: {self.catalog_path}")
        self._load_catalog_file(self.catalog_path)
        if not self.training and DEFAULT_DOWNLOADED_CATALOG.exists():
            self._load_catalog_file(DEFAULT_DOWNLOADED_CATALOG)
        for basin in self.by_basin:
            self.by_basin[basin].sort(key=lambda r: r.dt)

    def _load_catalog_file(self, path: Path) -> None:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            raw = json.loads(line)
            if self.training and not training_time(raw["time_key"]):
                continue
            paths = {
                key: remap_data_path(raw[key])
                for key in ["image", "gph", "sst", "label", "image_doc", "gph_doc", "sst_doc"]
                if raw.get(key)
            }
            row = CatalogRow(time_key=raw["time_key"], basin=raw["basin"], paths=paths)
            self.rows.append(row)
            self.by_key[(row.time_key, row.basin)] = row
            self.by_basin.setdefault(row.basin, []).append(row)

    def resolve_case(self, time_value: str, basin: str, nearest: bool = False, tolerance_hours: float = 6.0) -> CatalogRow | None:
        time_key = to_time_key(time_value)
        exact = self.by_key.get((time_key, basin))
        if exact or not nearest:
            return exact
        target = parse_time(time_key)
        candidates = (r for r in self.by_basin.get(basin, []) if r.dt <= target)
        latest = max(candidates, key=lambda r: r.dt, default=None)
        if latest is None or target - latest.dt > timedelta(hours=tolerance_hours):
            return None
        return latest

    def get_all_basins(self, time_value: str, basins: list[str] | None = None, nearest: bool = False) -> dict[str, Any]:
        time_key = to_time_key(time_value)
        selected = basins or BASINS
        out: dict[str, Any] = {}
        for basin in selected:
            row = self.resolve_case(time_key, basin, nearest=nearest)
            if row is not None and row.dt > parse_time(time_key):
                raise ValueError(f"Future observation for {basin} at {time_key}")
            if row is None:
                fallback = self.try_external_fallback(time_key, basin)
                if fallback.get("downloaded") and fallback.get("paths"):
                    row = CatalogRow(time_key=time_key, basin=basin, paths=fallback["paths"])
                    self.rows.append(row)
                    self.by_key[(row.time_key, row.basin)] = row
                    self.by_basin.setdefault(row.basin, []).append(row)
                    self.by_basin[basin].sort(key=lambda r: r.dt)
                    out[basin] = self.load_case(row)
                    out[basin]["history"] = [self.load_case(r, include_arrays=False) for r in self.get_history_rows(row)]
                    out[basin]["fallback"] = fallback
                    continue
                out[basin] = {
                    "available": False,
                    "basin": basin,
                    "requested_time": time_value,
                    "fallback": fallback,
                }
                continue
            out[basin] = self.load_case(row)
            out[basin]["history"] = [self.load_case(r, include_arrays=False) for r in self.get_history_rows(row)]
        return out

    def get_history_rows(self, row: CatalogRow) -> list[CatalogRow]:
        if not self.history_hours:
            return []
        if self.history_hours != 24:
            raise ValueError("Forecasts require a 24-hour history window")
        keys = [(to_time_key(row.dt - timedelta(hours=h)), row.basin)
                for h in (24, 18, 12, 6)]
        missing = [t for t, basin in keys if (t, basin) not in self.by_key]
        if missing and not self.training and os.getenv("TC_ALLOW_PARTIAL_HISTORY") != "1":
            raise ValueError(f"Missing history for {case_id(row)}: {missing}")
        return [self.by_key[key] for key in keys if key in self.by_key]

    def try_external_fallback(self, time_key: str, basin: str) -> dict[str, Any]:
        downloader = ExternalDataDownloader()
        if not downloader.enabled:
            return {"attempted": False, "reason": "external download disabled"}
        try:
            paths = downloader.ensure_case(DownloadRequest(time_key=time_key, basin=basin, missing_modalities=["case"]))
            return {"attempted": True, "downloaded": True, "paths": paths}
        except Exception as exc:
            return {"attempted": True, "downloaded": False, "error": str(exc)}

    def load_case(self, row: CatalogRow, include_arrays: bool = False) -> dict[str, Any]:
        label_path = row.paths.get("label")
        label = load_label(label_path) if label_path and Path(label_path).exists() else {}
        features = extract_features(row.paths)
        docs = {
            name: read_doc(row.paths[name])
            for name in ["image_doc", "gph_doc", "sst_doc"]
            if row.paths.get(name) and Path(row.paths[name]).exists()
        }
        case = {
            "available": True,
            "time_key": row.time_key,
            "basin": row.basin,
            "paths": row.paths,
            "features": features,
            "docs": docs,
            "label": label,
        }
        if include_arrays:
            case["arrays"] = {
                "image": load_image(row.paths["image"]),
                "gph": np.load(row.paths["gph"]).astype("float32"),
                "sst": np.load(row.paths["sst"]).astype("float32"),
            }
        return case


def read_doc(path: str, max_chars: int = 2200) -> str:
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return text[:max_chars]


def remap_data_path(path: str) -> str:
    replacements = {
        "../tc_data": DEFAULT_DATA_ROOT,
        "../tc_agent": DEFAULT_AGENT_ROOT,
        "data": DEFAULT_DATA_ROOT,
        "artifacts": DEFAULT_AGENT_ROOT,
    }
    normalized = str(path).replace("\\", "/")
    for old_prefix, new_prefix in replacements.items():
        if normalized.startswith(old_prefix):
            return str(Path(new_prefix) / normalized[len(old_prefix) :].lstrip("/"))
    return str(path)


def load_label(path: str) -> dict[str, Any]:
    raw = np.load(path, allow_pickle=True).item()
    return {
        "tc_count": int(raw.get("tc_count", 0)),
        "tc_positions": [list(x) for x in raw.get("tc_positions", [])],
        "tc_sids": list(raw.get("tc_sids", [])),
        "tc_msw": [to_optional_float(x) for x in raw.get("tc_msw", [])],
    }


def to_optional_float(value: Any) -> float | None:
    try:
        return None if value is None else float(value)
    except Exception:
        return None


def load_image(path: str) -> np.ndarray:
    raw = np.load(path, allow_pickle=True).item()
    return raw["image"].astype("float32")


def stats_numeric(arr: np.ndarray) -> dict[str, Any]:
    data = arr.astype("float32", copy=False)
    finite = np.isfinite(data)
    result = {"shape": list(data.shape), "finite_fraction": float(finite.mean()) if data.size else 0.0}
    if finite.any():
        vals = data[finite]
        result.update({"min": float(vals.min()), "max": float(vals.max()), "mean": float(vals.mean()), "std": float(vals.std())})
    return result


def extract_features(paths: dict[str, str]) -> dict[str, Any]:
    gph = np.load(paths["gph"], mmap_mode="r")
    sst = np.load(paths["sst"], mmap_mode="r")
    image = load_image(paths["image"])

    gph_levels = []
    for idx, level in enumerate(GPH_LEVELS_HPA):
        gph_levels.append({"level_hpa": level, **stats_numeric(gph[idx])})

    sst32 = sst.astype("float32")
    sst_finite = np.isfinite(sst32)
    favorable_fraction = 0.0
    if sst_finite.any():
        favorable_fraction = float((sst32[sst_finite] > 26.5).mean())

    image_finite = np.isfinite(image)
    cold_fraction = 0.0
    if image_finite.any():
        vals = image[image_finite]
        threshold = float(np.nanpercentile(vals, 10))
        cold_fraction = float((vals <= threshold).mean())

    return {
        "gph": {"levels": gph_levels},
        "sst": {**stats_numeric(sst32), "favorable_fraction_gt_26_5c": favorable_fraction},
        "image": {**stats_numeric(image), "coldest_decile_fraction": cold_fraction},
    }


def build_llm_case_package(
    case: dict[str, Any],
    include_label: bool = False,
    include_visual_data: bool = True,
    include_features: bool = False,
    include_docs: bool = False,
    gph_levels_hpa: list[int] | None = None,
    include_history: bool = True,
) -> dict[str, Any]:
    image_inputs: list[dict[str, Any]] = []
    # Only intensity and track use the four preceding 6-hourly observations.
    history = list(case.get("history", [])) if include_history else []
    package = {
        "basin": case["basin"],
        "history": [
            {
                "history_step": history_index + 1,
                "lag_hours": history_lag_hours(case, h),
                **(
                    {"visual_data": build_visual_data_payload(h, image_inputs=image_inputs, prefix=f"history_step_{history_index + 1}", gph_levels_hpa=gph_levels_hpa)}
                    if include_visual_data
                    else {}
                ),
                **({"features": h["features"]} if include_features else {}),
                **({"docs": h["docs"]} if include_docs else {}),
                **({"label": h.get("label")} if include_label else {}),
            }
            for history_index, h in enumerate(history)
        ],
    }
    if include_visual_data:
        package["visual_data"] = build_visual_data_payload(case, image_inputs=image_inputs, prefix="current", gph_levels_hpa=gph_levels_hpa)
        package["_image_inputs"] = image_inputs
    if include_features:
        package["features"] = case["features"]
    if include_docs:
        package["docs"] = case["docs"]
    if include_label:
        package["label"] = case.get("label")
    return package


def build_intensity_case_package(
    case: dict[str, Any],
    detection: dict[str, Any],
    *,
    include_label: bool = False,
    crop_radius_deg: float = 10.0,
    gph_levels_hpa: list[int] | None = None,
) -> dict[str, Any]:
    image_inputs: list[dict[str, Any]] = []
    storms = detection.get("detections", []) if isinstance(detection, dict) else []
    history = list(case.get("history", []))
    package = {
        "basin": case["basin"],
        "crop_policy": {
            "type": "storm_centered_local_crops",
            "radius_deg": crop_radius_deg,
            "description": "Intensity visual inputs are storm-centered local crops around audited detection centers. Satellite, SST, and GPH crops are attached as separate images; basin-wide images are not attached for this stage.",
        },
        "local_visual_data": [
            build_storm_local_visual_data(
                case,
                image_inputs=image_inputs,
                storm=storm,
                prefix=f"current_storm_{idx + 1}",
                crop_radius_deg=crop_radius_deg,
                gph_levels_hpa=gph_levels_hpa,
            )
            for idx, storm in enumerate(storms)
        ],
        "history": [
            {
                "history_step": history_index + 1,
                "lag_hours": history_lag_hours(case, h),
                "local_visual_data": [
                    build_storm_local_visual_data(
                        h,
                        image_inputs=image_inputs,
                        storm=storm,
                        prefix=f"history_step_{history_index + 1}_storm_{idx + 1}",
                        crop_radius_deg=crop_radius_deg,
                        gph_levels_hpa=gph_levels_hpa,
                    )
                    for idx, storm in enumerate(storms)
                ],
                **({"label": h.get("label")} if include_label else {}),
            }
            for history_index, h in enumerate(history)
        ],
    }
    package["_image_inputs"] = image_inputs
    if include_label:
        package["label"] = case.get("label")
    return package


def history_lag_hours(current: dict[str, Any], historical: dict[str, Any]) -> int | None:
    try:
        delta = parse_time(current["time_key"]) - parse_time(historical["time_key"])
    except (KeyError, TypeError, ValueError):
        return None
    return max(0, int(delta.total_seconds() // 3600))


def build_visual_data_payload(
    case: dict[str, Any],
    image_inputs: list[dict[str, Any]],
    prefix: str,
    gph_levels_hpa: list[int] | None = None,
) -> dict[str, Any]:
    paths = case.get("paths", {})
    basin = case.get("basin")
    bounds = BASIN_BOUNDS.get(basin, {})
    assets = []
    if path_exists(paths.get("image")):
        image = load_image(paths["image"])
        image_pil = array_to_pil(image, cmap="gray")
        assets.append(
            add_image_input(
                image_inputs,
                image=image_pil,
                label=f"{prefix}: satellite image",
                modality="satellite_image",
                units="dataset-native brightness/IR-like values",
            )
        )
    if path_exists(paths.get("sst")):
        sst = np.load(paths["sst"], mmap_mode="r").astype("float32")
        sst_pil = array_to_pil(sst, cmap="turbo", vmin=-2.0, vmax=32.0)
        assets.append(
            add_image_input(
                image_inputs,
                image=sst_pil,
                label=f"{prefix}: sea-surface temperature",
                modality="sea_surface_temperature",
                units="degrees Celsius",
            )
        )
    gph_assets = []
    gph_asset_levels: list[int] = []
    gph_shape = None
    if path_exists(paths.get("gph")):
        gph = np.load(paths["gph"], mmap_mode="r").astype("float32")
        gph_shape = list(gph.shape)
        for idx, level in enumerate(GPH_LEVELS_HPA[: gph.shape[0]]):
            if gph_levels_hpa is not None and level not in gph_levels_hpa:
                continue
            gph_pil = array_to_pil(gph[idx], cmap="viridis")
            gph_asset_levels.append(level)
            gph_assets.append(
                add_image_input(
                    image_inputs,
                    image=gph_pil,
                    label=f"{prefix}: GPH {level} hPa",
                    modality="geopotential_height",
                    units="geopotential-height-like meters",
                    level_hpa=level,
                )
            )

    return {
        "description": "Images are rendered in memory from the original arrays and attached directly to the multimodal request.",
        "grid_geometry": {
            "basin": basin,
            "lat_bounds": bounds.get("lat"),
            "lon_bounds_0_360": bounds.get("lon"),
            "orientation": "Arrays are basin crops. Values are ordered by array row/column; use bounds for approximate geographic context.",
        },
        "image_assets": assets,
        "gph": {
            "modality": "geopotential_height",
            "units": "geopotential-height-like meters",
            "source_format": "numeric .npy with shape [level, lat, lon]",
            "original_shape": gph_shape,
            "levels_hpa": gph_asset_levels,
            "image_assets": gph_assets,
        },
    }


def build_storm_local_visual_data(
    case: dict[str, Any],
    *,
    image_inputs: list[dict[str, Any]],
    storm: dict[str, Any],
    prefix: str,
    crop_radius_deg: float,
    gph_levels_hpa: list[int] | None = None,
) -> dict[str, Any]:
    paths = case.get("paths", {})
    basin = case.get("basin")
    bounds = BASIN_BOUNDS.get(basin, {})
    center = coerce_storm_center(storm)
    if center is None:
        return {
            "available": False,
            "reason": "missing_center",
        }

    lat, lon = center
    crop_meta = {
        "center": {"lat": lat, "lon": lon},
        "radius_deg": crop_radius_deg,
        "lat_bounds": bounds.get("lat"),
        "lon_bounds_0_360": bounds.get("lon"),
        "orientation": "Local crops are approximate center-centered slices from basin-cropped arrays using basin bounds.",
    }
    panels: list[tuple[str, Image.Image, dict[str, Any], str, str]] = []
    if path_exists(paths.get("image")):
        image = load_image(paths["image"])
        crop, window = crop_array_around_center(image, basin=basin, lat=lat, lon=lon, radius_deg=crop_radius_deg)
        panels.append(("satellite_image", array_to_pil(crop, cmap="gray"), window, "dataset-native brightness/IR-like values", "satellite crop"))
    if path_exists(paths.get("sst")):
        sst = np.load(paths["sst"], mmap_mode="r").astype("float32")
        crop, window = crop_array_around_center(sst, basin=basin, lat=lat, lon=lon, radius_deg=crop_radius_deg)
        panels.append(("sea_surface_temperature", array_to_pil(crop, cmap="turbo", vmin=-2.0, vmax=32.0), window, "degrees Celsius", "SST crop"))

    gph_levels = []
    if path_exists(paths.get("gph")):
        gph = np.load(paths["gph"], mmap_mode="r").astype("float32")
        for idx, level in enumerate(GPH_LEVELS_HPA[: gph.shape[0]]):
            if gph_levels_hpa is not None and level not in gph_levels_hpa:
                continue
            crop, window = crop_array_around_center(gph[idx], basin=basin, lat=lat, lon=lon, radius_deg=crop_radius_deg)
            gph_levels.append(level)
            panels.append(
                (
                    f"geopotential_height_{level}hPa",
                    array_to_pil(crop, cmap="viridis"),
                    window,
                    "geopotential-height-like meters",
                    f"GPH {level} hPa crop",
                )
            )

    assets = []
    for name, image, window, units, label_suffix in panels:
        asset = add_image_input(
            image_inputs,
            image=image,
            label=f"{prefix}: local {label_suffix}",
            modality=f"local_{name}",
            units=units,
        )
        asset["crop_window"] = window
        assets.append(asset)

    return {
        "available": True,
        "crop_geometry": crop_meta,
        "image_assets": assets,
        "gph": {
            "modality": "local_geopotential_height",
            "levels_hpa": gph_levels,
        },
    }


def coerce_storm_center(storm: dict[str, Any]) -> tuple[float, float] | None:
    center = storm.get("center") if isinstance(storm.get("center"), dict) else {}
    lat = storm.get("center_lat", center.get("lat"))
    lon = storm.get("center_lon", center.get("lon"))
    try:
        return float(lat), float(lon)
    except (TypeError, ValueError):
        return None


def crop_array_around_center(
    arr: np.ndarray,
    *,
    basin: str,
    lat: float,
    lon: float,
    radius_deg: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    data = np.asarray(arr)
    if data.ndim != 2:
        data = np.squeeze(data)
    if data.ndim != 2:
        return data, {"available": False, "reason": f"unsupported_shape_{list(np.asarray(arr).shape)}"}
    bounds = BASIN_BOUNDS.get(basin)
    if not bounds:
        return data, {"available": False, "reason": "missing_basin_bounds"}
    lat_min, lat_max = bounds["lat"]
    lon_min, lon_max = bounds["lon"]
    lon360 = normalize_lon_360(lon)
    height, width = data.shape
    lat_span = max(lat_max - lat_min, 1e-6)
    lon_span = max(lon_max - lon_min, 1e-6)
    row = int(round((lat_max - lat) / lat_span * (height - 1)))
    col = int(round((lon360 - lon_min) / lon_span * (width - 1)))
    row_radius = max(4, int(round(abs(radius_deg) / lat_span * height)))
    col_radius = max(4, int(round(abs(radius_deg) / lon_span * width)))
    r0 = max(0, row - row_radius)
    r1 = min(height, row + row_radius + 1)
    c0 = max(0, col - col_radius)
    c1 = min(width, col + col_radius + 1)
    if r0 >= r1 or c0 >= c1:
        return data, {"available": False, "reason": "empty_crop", "center_pixel": {"row": row, "col": col}}
    window = {
        "available": True,
        "center_pixel": {"row": row, "col": col},
        "row_range": [r0, r1],
        "col_range": [c0, c1],
        "source_shape": [height, width],
        "crop_shape": [r1 - r0, c1 - c0],
    }
    return data[r0:r1, c0:c1], window


def compose_crop_panel(images: list[Image.Image]) -> Image.Image:
    if not images:
        return Image.new("RGB", (1, 1), "white")
    heights = [img.height for img in images]
    target_h = max(heights)
    resized = []
    for img in images:
        rgb = img.convert("RGB")
        if rgb.height != target_h:
            width = max(1, int(round(rgb.width * target_h / max(rgb.height, 1))))
            rgb = rgb.resize((width, target_h), Image.Resampling.BILINEAR)
        resized.append(rgb)
    gap = 4
    total_w = sum(img.width for img in resized) + gap * (len(resized) - 1)
    out = Image.new("RGB", (total_w, target_h), "white")
    x = 0
    for img in resized:
        out.paste(img, (x, 0))
        x += img.width + gap
    return out


def path_exists(path: str | None) -> bool:
    return bool(path) and Path(path).exists()


def add_image_input(image_inputs: list[dict[str, Any]], *, image: Image.Image, label: str, modality: str, units: str, level_hpa: int | None = None) -> dict[str, Any]:
    image_id = f"image_{len(image_inputs) + 1}"
    public_item = {
        "id": image_id,
        "label": label,
        "modality": modality,
        "units": units,
        "size": list(image.size),
        **({"level_hpa": level_hpa} if level_hpa is not None else {}),
    }
    image_inputs.append({**public_item, "_pil_image": image})
    return public_item


def array_to_pil(arr: np.ndarray, *, cmap: str, vmin: float | None = None, vmax: float | None = None) -> Image.Image:
    data = np.asarray(arr, dtype="float32")
    finite = np.isfinite(data)
    if not finite.any():
        normalized = np.zeros(data.shape, dtype="float32")
    else:
        lo = float(vmin) if vmin is not None else float(np.nanpercentile(data, 2))
        hi = float(vmax) if vmax is not None else float(np.nanpercentile(data, 98))
        if hi <= lo:
            hi = lo + 1.0
        normalized = np.clip((np.nan_to_num(data, nan=lo) - lo) / (hi - lo), 0.0, 1.0)
    rgb = apply_colormap(normalized, cmap)
    return Image.fromarray(rgb, mode="RGB")


def apply_colormap(normalized: np.ndarray, cmap: str) -> np.ndarray:
    try:
        import matplotlib.colormaps as colormaps

        colors = colormaps[cmap](normalized)[..., :3]
        return (colors * 255).astype("uint8")
    except Exception:
        gray = (normalized * 255).astype("uint8")
        return np.stack([gray, gray, gray], axis=-1)


def pil_to_png_bytes(image: Image.Image) -> bytes:
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()

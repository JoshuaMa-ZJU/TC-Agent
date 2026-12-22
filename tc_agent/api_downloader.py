"""Download raw GridSat and ERA5 fields from official data services."""

from __future__ import annotations

import os
import json
import subprocess
import sys
import time
from dataclasses import asdict
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from .basin_processor import process_supplemental_bundle
from .geo import BASIN_BOUNDS, signed_lon

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AGENT_ROOT = Path(os.getenv("TC_AGENT_ROOT", str(PACKAGE_ROOT / "artifacts")))


@dataclass
class DownloadRequest:
    time_key: str
    basin: str
    missing_modalities: list[str]


@dataclass
class SupplementalDownloadRequest:
    time_key: str
    basin: str
    stage: str
    reason: str
    centers: list[dict[str, float]] = field(default_factory=list)
    era5_pressure_variables: list[str] = field(default_factory=list)
    era5_single_variables: list[str] = field(default_factory=list)
    gridsat_variables: list[str] = field(default_factory=list)


class ExternalDataDownloader:
    """GRIDSAT/ERA5 fallback and supplemental downloader.

    Downloads are disabled by default. Set TC_AGENT_ENABLE_EXTERNAL_DOWNLOAD=1 to enable them.
    ERA5 uses cdsapi and reads credentials from ~/.cdsapirc or CDSAPI_URL/CDSAPI_KEY.
    GRIDSAT uses TC_GRIDSAT_ROOT_URL when provided; otherwise it falls back to
    the public NCEI GridSat-B1 access root.
    """

    def __init__(self, cache_dir: str | Path | None = None):
        self.cache_dir = Path(cache_dir or os.getenv("TC_AGENT_CACHE_DIR", str(DEFAULT_AGENT_ROOT / "cache")))
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def enabled(self) -> bool:
        return os.getenv("TC_AGENT_ENABLE_EXTERNAL_DOWNLOAD", "0") == "1"

    @property
    def async_supplemental_enabled(self) -> bool:
        return os.getenv("TC_AGENT_SUPPLEMENTAL_ASYNC", "1") == "1"

    @property
    def supplemental_wait_seconds(self) -> float:
        return float(os.getenv("TC_AGENT_SUPPLEMENTAL_WAIT_SECONDS", "30"))

    def ensure_case(self, request: DownloadRequest) -> dict[str, str]:
        if not self.enabled:
            raise RuntimeError(
                "External data fallback is disabled by TC_AGENT_ENABLE_EXTERNAL_DOWNLOAD=0. "
                "Set TC_AGENT_ENABLE_EXTERNAL_DOWNLOAD=1 after configuring GRIDSAT and ERA5 credentials."
            )
        supplemental = SupplementalDownloadRequest(
            time_key=request.time_key,
            basin=request.basin,
            stage="case",
            reason="The local multimodal case is unavailable; downloading external data for inference.",
            era5_pressure_variables=["geopotential"],
            era5_single_variables=["sea_surface_temperature"],
            gridsat_variables=["ir_brightness_temperature"],
        )
        result = self.ensure_supplemental(supplemental)
        processed = result.get("processed_paths", {})
        paths = build_case_paths(request.time_key, request.basin, processed)
        required = ["image", "gph", "sst", "image_doc", "gph_doc", "sst_doc"]
        missing = [key for key in required if key not in paths or not Path(paths[key]).exists()]
        if missing:
            messages = "; ".join(result.get("messages", []))
            raise RuntimeError(f"Downloaded case is incomplete; missing {missing}. {messages}")
        label = ensure_empty_label(paths["gph"], request.time_key, request.basin)
        paths["label"] = str(label)
        record_downloaded_case(self.cache_dir, request.time_key, request.basin, paths)
        return paths

    def ensure_supplemental(self, request: SupplementalDownloadRequest) -> dict[str, Any]:
        if self.async_supplemental_enabled and request.stage != "case":
            return self.ensure_supplemental_async(request)
        return self.ensure_supplemental_sync(request)

    def ensure_supplemental_async(self, request: SupplementalDownloadRequest) -> dict[str, Any]:
        cached_paths = cached_raw_paths(request, self.supplemental_dir(request))
        if all_requested_cached(request, cached_paths):
            return self.ensure_supplemental_sync(request)

        job = self.start_supplemental_worker(request)
        wait_until = time.time() + max(0.0, self.supplemental_wait_seconds)
        while time.time() < wait_until:
            cached_paths = cached_raw_paths(request, self.supplemental_dir(request))
            if all_requested_cached(request, cached_paths):
                result = self.ensure_supplemental_sync(request)
                result["async"] = {"status": "completed_within_wait", **serializable_job(job)}
                return result
            if job.get("process") is not None and job["process"].poll() is not None:
                break
            time.sleep(0.5)

        status = self.read_job_status(request)
        result: dict[str, Any] = {
            "attempted": self.enabled,
            "enabled": self.enabled,
            "reason": request.reason,
            "paths": cached_paths,
            "processed_paths": {},
            "messages": [
                "Supplemental download is running asynchronously and did not complete within the local wait window.",
                f"Set TC_AGENT_SUPPLEMENTAL_WAIT_SECONDS to wait longer, or rerun after the cache is populated: {self.supplemental_dir(request)}",
            ],
            "async": {
                "status": "pending",
                "wait_seconds": self.supplemental_wait_seconds,
                "job_dir": str(self.supplemental_dir(request)),
                "status_file": str(self.job_status_path(request)),
                "worker_pid": job.get("pid"),
                "worker_already_running": job.get("already_running", False),
                "last_status": status,
            },
        }
        if status.get("status") == "failed":
            result["async"]["status"] = "failed"
            result["messages"].append(status.get("error", "Supplemental background download failed."))
        return result

    def ensure_supplemental_sync(self, request: SupplementalDownloadRequest) -> dict[str, Any]:
        result: dict[str, Any] = {
            "attempted": self.enabled,
            "enabled": self.enabled,
            "reason": request.reason,
            "paths": {},
            "messages": [],
        }
        if not self.enabled:
            result["messages"].append(
                "Supplemental download was requested but disabled by TC_AGENT_ENABLE_EXTERNAL_DOWNLOAD=0. Set TC_AGENT_ENABLE_EXTERNAL_DOWNLOAD=1 and configure CDS/GRIDSAT credentials."
            )
            return result

        if request.era5_pressure_variables:
            status = self.download_era5_pressure(request)
            result["messages"].extend(status.pop("messages", []))
            if status.get("path"):
                result["paths"]["era5_pressure"] = status["path"]
        if request.era5_single_variables:
            status = self.download_era5_single(request)
            result["messages"].extend(status.pop("messages", []))
            if status.get("path"):
                result["paths"]["era5_single"] = status["path"]
        if request.gridsat_variables:
            status = self.download_gridsat(request)
            result["messages"].extend(status.pop("messages", []))
            if status.get("path"):
                result["paths"]["gridsat"] = status["path"]
        if result["paths"]:
            try:
                processed = process_supplemental_bundle(
                    time_key=request.time_key,
                    basin=request.basin,
                    stage=request.stage,
                    raw_paths=result["paths"],
                )
                result["processed_paths"] = processed
                result["messages"].append("Processed supplemental raw files into basin-cropped multimodal artifacts.")
            except Exception as exc:
                result["processed_paths"] = {}
                result["messages"].append(f"Supplemental preprocessing failed: {exc}")
        return result

    def start_supplemental_worker(self, request: SupplementalDownloadRequest) -> dict[str, Any]:
        job_dir = self.supplemental_dir(request)
        job_dir.mkdir(parents=True, exist_ok=True)
        request_path = job_dir / "request.json"
        request_path.write_text(json.dumps(asdict(request), ensure_ascii=False, indent=2), encoding="utf-8")
        status = self.read_job_status(request)
        if status.get("status") == "running" and pid_alive(status.get("pid")):
            return {"job_dir": str(job_dir), "pid": status.get("pid"), "already_running": True, "process": None}

        status_path = self.job_status_path(request)
        status_path.write_text(
            json.dumps({"status": "starting", "pid": None, "request": asdict(request), "updated_at": time.time()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        env = os.environ.copy()
        env["TC_AGENT_SUPPLEMENTAL_ASYNC"] = "0"
        process = subprocess.Popen(
            [sys.executable, "-m", "tc_agent.download_worker", str(request_path), str(self.cache_dir)],
            cwd=str(Path(__file__).resolve().parents[1]),
            env=env,
            stdout=(job_dir / "worker.out").open("ab"),
            stderr=(job_dir / "worker.err").open("ab"),
            start_new_session=True,
        )
        status_path.write_text(
            json.dumps({"status": "running", "pid": process.pid, "request": asdict(request), "updated_at": time.time()}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return {"job_dir": str(job_dir), "pid": process.pid, "already_running": False, "process": process}


def serializable_job(job: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in job.items() if key != "process"}

    def read_job_status(self, request: SupplementalDownloadRequest) -> dict[str, Any]:
        path = self.job_status_path(request)
        if not path.exists():
            return {}
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"status": "unreadable", "error": str(exc)}

    def job_status_path(self, request: SupplementalDownloadRequest) -> Path:
        return self.supplemental_dir(request) / "job_status.json"

    def download_era5_pressure(self, request: SupplementalDownloadRequest) -> dict[str, Any]:
        path = self.supplemental_dir(request) / "era5_pressure.nc"
        if path.exists() and path.stat().st_size > 0:
            return {"path": str(path), "messages": [f"Using cached ERA5 pressure file: {path}"]}
        try:
            import cdsapi
        except Exception as exc:
            return {"messages": [f"cdsapi is not installed or unavailable: {exc}"]}
        if not cds_credentials_available():
            return {"messages": ["CDS credentials not found. Provide ~/.cdsapirc or CDSAPI_URL/CDSAPI_KEY."]}
        dt = parse_time_key(request.time_key)
        payload = {
            "product_type": ["reanalysis"],
            "variable": request.era5_pressure_variables,
            "year": [dt.strftime("%Y")],
            "month": [dt.strftime("%m")],
            "day": [dt.strftime("%d")],
            "time": [dt.strftime("%H:%M")],
            "pressure_level": ["1000", "850", "700", "500", "300", "200"],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": basin_area(request.basin, request.centers),
        }
        try:
            cdsapi.Client().retrieve("reanalysis-era5-pressure-levels", payload, str(path))
            return {"path": str(path), "messages": [f"Downloaded ERA5 pressure diagnostics: {path}"]}
        except Exception as exc:
            return {"messages": [f"ERA5 pressure download failed: {exc}"]}

    def download_era5_single(self, request: SupplementalDownloadRequest) -> dict[str, Any]:
        path = self.supplemental_dir(request) / "era5_single.nc"
        if path.exists() and path.stat().st_size > 0:
            return {"path": str(path), "messages": [f"Using cached ERA5 single-level file: {path}"]}
        try:
            import cdsapi
        except Exception as exc:
            return {"messages": [f"cdsapi is not installed or unavailable: {exc}"]}
        if not cds_credentials_available():
            return {"messages": ["CDS credentials not found. Provide ~/.cdsapirc or CDSAPI_URL/CDSAPI_KEY."]}
        dt = parse_time_key(request.time_key)
        payload = {
            "product_type": ["reanalysis"],
            "variable": request.era5_single_variables,
            "year": [dt.strftime("%Y")],
            "month": [dt.strftime("%m")],
            "day": [dt.strftime("%d")],
            "time": [dt.strftime("%H:%M")],
            "data_format": "netcdf",
            "download_format": "unarchived",
            "area": basin_area(request.basin, request.centers),
        }
        try:
            cdsapi.Client().retrieve("reanalysis-era5-single-levels", payload, str(path))
            return {"path": str(path), "messages": [f"Downloaded ERA5 single-level diagnostics: {path}"]}
        except Exception as exc:
            return {"messages": [f"ERA5 single-level download failed: {exc}"]}

    def download_gridsat(self, request: SupplementalDownloadRequest) -> dict[str, Any]:
        dt = parse_time_key(request.time_key)
        if dt.hour % 3 or dt.minute or dt.second:
            return {"messages": ["No exact GridSat observation at this initialization time."]}
        path = self.supplemental_dir(request) / "gridsat.nc"
        if path.exists() and path.stat().st_size > 0:
            return {"path": str(path), "messages": [f"Using cached GRIDSAT file: {path}"]}
        try:
            import requests
        except Exception as exc:
            return {"messages": [f"requests unavailable for GRIDSAT download: {exc}"]}
        url = gridsat_url(dt)
        try:
            with requests.get(url, stream=True, timeout=180) as response:
                response.raise_for_status()
                with path.open("wb") as f:
                    for chunk in response.iter_content(chunk_size=1024 * 1024):
                        if chunk:
                            f.write(chunk)
            return {"path": str(path), "messages": [f"Downloaded GRIDSAT diagnostics: {path}", f"source={url}"]}
        except Exception as exc:
            return {"messages": [f"GRIDSAT download failed from {url}: {exc}"]}

    def supplemental_dir(self, request: SupplementalDownloadRequest) -> Path:
        path = self.cache_dir / "supplemental" / request.time_key / request.basin / request.stage
        path.mkdir(parents=True, exist_ok=True)
        return path


def parse_time_key(time_key: str) -> datetime:
    return datetime.strptime(time_key, "%Y%m%d_%H%M")


def cds_credentials_available() -> bool:
    return (Path.home() / ".cdsapirc").exists() or (bool(os.getenv("CDSAPI_URL")) and bool(os.getenv("CDSAPI_KEY")))


def basin_area(basin: str, centers: list[dict[str, float]] | None = None) -> list[float]:
                                                                             
                                                                                   
    if centers:
        lats = [float(c["lat"]) for c in centers]
        lons = [signed_lon(float(c["lon"])) for c in centers]
        north = min(70.0, max(lats) + 8.0)
        south = max(-60.0, min(lats) - 8.0)
        west = max(-180.0, min(lons) - 8.0)
        east = min(180.0, max(lons) + 8.0)
        return [round(north, 2), round(west, 2), round(south, 2), round(east, 2)]

    bounds = BASIN_BOUNDS.get(basin)
    if not bounds:
        return [60.0, -180.0, -60.0, 180.0]
    lat_min, lat_max = bounds["lat"]
    lon_min, lon_max = bounds["lon"]
    west = signed_lon(lon_min)
    east = signed_lon(lon_max)
    if west > east:
                                                                               
                                                                             
        west, east = -180.0, 180.0
    return [lat_max, west, lat_min, east]


def gridsat_url(dt: datetime) -> str:
    root = os.getenv(
        "TC_GRIDSAT_ROOT_URL",
        "https://www.ncei.noaa.gov/data/geostationary-ir-channel-brightness-temperature-gridsat-b1/access",
    ).rstrip("/")
                                                                           
    if dt.hour % 3 or dt.minute or dt.second:
        raise ValueError("GridSat requires an exact three-hour timestamp")
    hour = dt.hour
    return f"{root}/{dt:%Y}/GRIDSAT-B1.{dt:%Y.%m.%d}.{hour:02d}.v02r01.nc"


def build_case_paths(time_key: str, basin: str, processed: dict[str, str]) -> dict[str, str]:
    paths: dict[str, str] = {}
    mapping = {
        "image": "processed_image",
        "gph": "processed_gph",
        "sst": "processed_sst",
        "image_doc": "processed_image_doc",
        "gph_doc": "processed_gph_doc",
        "sst_doc": "processed_sst_doc",
    }
    for case_key, processed_key in mapping.items():
        value = processed.get(processed_key)
        if value:
            paths[case_key] = value
    return paths


def ensure_empty_label(gph_path: str, time_key: str, basin: str) -> Path:
    out_dir = Path(gph_path).parent
    label_path = out_dir / f"{time_key}_{basin}_label.npy"
    if not label_path.exists():
        np.save(label_path, {"tc_count": 0, "tc_positions": [], "tc_sids": [], "tc_msw": []})
    return label_path


def record_downloaded_case(cache_dir: Path, time_key: str, basin: str, paths: dict[str, str]) -> None:
    catalog = cache_dir / "downloaded_catalog.jsonl"
    record = {"time_key": time_key, "basin": basin, **paths}
    existing = []
    if catalog.exists():
        existing = [json.loads(line) for line in catalog.read_text(encoding="utf-8").splitlines() if line.strip()]
    updated = [row for row in existing if not (row.get("time_key") == time_key and row.get("basin") == basin)]
    updated.append(record)
    catalog.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in updated) + "\n", encoding="utf-8")


def cached_raw_paths(request: SupplementalDownloadRequest, directory: Path) -> dict[str, str]:
    paths: dict[str, str] = {}
    candidates = {
        "era5_pressure": (request.era5_pressure_variables, directory / "era5_pressure.nc"),
        "era5_single": (request.era5_single_variables, directory / "era5_single.nc"),
        "gridsat": (request.gridsat_variables, directory / "gridsat.nc"),
    }
    for key, (variables, path) in candidates.items():
        if variables and path.exists() and path.stat().st_size > 0:
            paths[key] = str(path)
    return paths


def all_requested_cached(request: SupplementalDownloadRequest, paths: dict[str, str]) -> bool:
    if request.era5_pressure_variables and "era5_pressure" not in paths:
        return False
    if request.era5_single_variables and "era5_single" not in paths:
        return False
    if request.gridsat_variables and "gridsat" not in paths:
        return False
    return bool(request.era5_pressure_variables or request.era5_single_variables or request.gridsat_variables)


def pid_alive(pid: Any) -> bool:
    if not pid:
        return False
    try:
        os.kill(int(pid), 0)
        return True
    except OSError:
        return False

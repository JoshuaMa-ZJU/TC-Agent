"""Convert raw meteorological products into basin-aligned model arrays."""

from __future__ import annotations

from pathlib import Path
import os
from typing import Any

import numpy as np

from .geo import BASIN_BOUNDS, signed_lon

ERA5_LEVELS_HPA = [1000, 850, 700, 500, 300, 200]
G = 9.80665
PACKAGE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AGENT_ROOT = Path(os.getenv("TC_AGENT_ROOT", str(PACKAGE_ROOT / "artifacts")))


def process_supplemental_bundle(
    *,
    time_key: str,
    basin: str,
    stage: str,
    raw_paths: dict[str, str],
    output_root: str | Path | None = None,
) -> dict[str, str]:
    output_root = output_root or os.getenv("TC_AGENT_PROCESSED_DIR", str(DEFAULT_AGENT_ROOT / "cache" / "processed"))
    out_dir = Path(output_root) / time_key / basin / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    processed: dict[str, str] = {}

    if raw_paths.get("era5_pressure"):
        processed.update(process_era5_pressure(raw_paths["era5_pressure"], basin, out_dir, time_key))
    if raw_paths.get("era5_single"):
        processed.update(process_era5_single(raw_paths["era5_single"], basin, out_dir, time_key))
    if raw_paths.get("gridsat"):
        processed.update(process_gridsat(raw_paths["gridsat"], basin, out_dir, time_key))
    return processed


def process_era5_pressure(path: str, basin: str, out_dir: Path, time_key: str) -> dict[str, str]:
    import xarray as xr

    ds = xr.open_dataset(path)
    ds = crop_dataset_to_basin(ds, basin)
    level_name = first_present_coord(ds, ["pressure_level", "level", "isobaricInhPa"])
    result: dict[str, str] = {}

    z_name = first_present(ds, ["z", "geopotential"])
    if z_name and level_name:
        z_units = str(ds[z_name].attrs.get("units", "")).lower()
        z_standard_name = str(ds[z_name].attrs.get("standard_name", "")).lower()
        z_long_name = str(ds[z_name].attrs.get("long_name", "")).lower()
        is_geopotential = (
            "m**2 s**-2" in z_units
            or "m2 s-2" in z_units
            or "m^2" in z_units
            or z_name == "z"
            or "geopotential" in z_standard_name
            or "geopotential" in z_long_name
        )
        layers = []
        for level in ERA5_LEVELS_HPA:
            da = select_level(ds[z_name], level_name, level)
            if da is None:
                continue
            arr = da.squeeze().values.astype("float32")
                                                                                                
            if is_geopotential:
                arr = arr / G
            layers.append(arr)
        if len(layers) == len(ERA5_LEVELS_HPA):
            gph = np.stack(layers).astype("float16")
            p = out_dir / f"{time_key}_{basin}_gph.npy"
            np.save(p, gph)
            result["processed_gph"] = str(p)
            write_doc(out_dir / f"{time_key}_{basin}_gph.md", summarize_gph(gph))
            result["processed_gph_doc"] = str(out_dir / f"{time_key}_{basin}_gph.md")

    vars_to_save = {}
    for var in ["u", "v", "vo", "d", "w", "u_component_of_wind", "v_component_of_wind", "vorticity", "divergence", "vertical_velocity"]:
        if var in ds:
            vars_to_save[var] = ds[var].squeeze().values.astype("float32")
    if vars_to_save:
        p = out_dir / f"{time_key}_{basin}_era5_pressure_extra.npz"
        np.savez_compressed(p, **vars_to_save)
        result["processed_era5_pressure_extra"] = str(p)
        write_doc(out_dir / f"{time_key}_{basin}_era5_pressure_extra.md", summarize_npz_vars(vars_to_save))
        result["processed_era5_pressure_extra_doc"] = str(out_dir / f"{time_key}_{basin}_era5_pressure_extra.md")
    return result


def process_era5_single(path: str, basin: str, out_dir: Path, time_key: str) -> dict[str, str]:
    import xarray as xr

    ds = crop_dataset_to_basin(xr.open_dataset(path), basin)
    result: dict[str, str] = {}
    sst_name = first_present(ds, ["sst", "sea_surface_temperature"])
    if sst_name:
        sst = ds[sst_name].squeeze().values.astype("float32")
                                                                      
        if np.nanmean(sst) > 100:
            sst = sst - 273.15
        p = out_dir / f"{time_key}_{basin}_sst.npy"
        np.save(p, sst.astype("float16"))
        result["processed_sst"] = str(p)
        write_doc(out_dir / f"{time_key}_{basin}_sst.md", summarize_sst(sst))
        result["processed_sst_doc"] = str(out_dir / f"{time_key}_{basin}_sst.md")

    extras = {}
    for var in ["msl", "mean_sea_level_pressure", "u10", "v10", "10m_u_component_of_wind", "10m_v_component_of_wind"]:
        if var in ds:
            arr = ds[var].squeeze().values.astype("float32")
            if var in {"msl", "mean_sea_level_pressure"} and np.nanmean(arr) > 2000:
                arr = arr / 100.0
            extras[var] = arr
    if extras:
        p = out_dir / f"{time_key}_{basin}_era5_single_extra.npz"
        np.savez_compressed(p, **extras)
        result["processed_era5_single_extra"] = str(p)
        write_doc(out_dir / f"{time_key}_{basin}_era5_single_extra.md", summarize_npz_vars(extras))
        result["processed_era5_single_extra_doc"] = str(out_dir / f"{time_key}_{basin}_era5_single_extra.md")
    return result


def process_gridsat(path: str, basin: str, out_dir: Path, time_key: str) -> dict[str, str]:
    import xarray as xr

    ds = crop_dataset_to_basin(xr.open_dataset(path), basin)
    var = first_present(ds, ["irwin_cdr", "irwin_vza_adj", "ch4", "ir_brightness_temperature"])
    if not var:
        return {}
    image = ds[var].squeeze().values.astype("float32")
                                                                                      
    p = out_dir / f"{time_key}_{basin}_image.npy"
    np.save(p, {"image": image.astype("float16")})
    doc = out_dir / f"{time_key}_{basin}.md"
    write_doc(doc, summarize_image(image))
    return {"processed_image": str(p), "processed_image_doc": str(doc)}


def crop_dataset_to_basin(ds: Any, basin: str) -> Any:
    lat_name = first_present_coord(ds, ["lat", "latitude", "y"])
    lon_name = first_present_coord(ds, ["lon", "longitude", "x"])
    bounds = BASIN_BOUNDS.get(basin)
    if not lat_name or not lon_name or not bounds:
        return ds
    lat_min, lat_max = bounds["lat"]
    lon_min, lon_max = bounds["lon"]
    lon = ds[lon_name]
    if float(lon.max()) <= 180 and lon_min > 180:
        lon_min, lon_max = signed_lon(lon_min), signed_lon(lon_max)
                            
    lat = ds[lat_name]
    lat_slice = slice(lat_max, lat_min) if float(lat[0]) > float(lat[-1]) else slice(lat_min, lat_max)
    cropped = ds.sel({lat_name: lat_slice})
    try:
        if lon_min <= lon_max:
            cropped = cropped.sel({lon_name: slice(lon_min, lon_max)})
        else:
                                                                  
            a = cropped.sel({lon_name: slice(lon_min, float(lon.max()))})
            b = cropped.sel({lon_name: slice(float(lon.min()), lon_max)})
            import xarray as xr
            cropped = xr.concat([a, b], dim=lon_name)
    except Exception:
        pass
    return cropped


def first_present(ds: Any, names: list[str]) -> str | None:
    for name in names:
        if name in ds.data_vars:
            return name
    return None


def first_present_coord(ds: Any, names: list[str]) -> str | None:
    for name in names:
        if name in ds.coords or name in ds.dims:
            return name
    return None


def select_level(da: Any, level_name: str, level: int) -> Any | None:
    try:
        if level_name not in da.coords:
            return None
        coord = da.coords[level_name]
        scale = 100 if str(coord.attrs.get("units", "")).lower() == "pa" else 1
        if coord.ndim == 0:
            return da if float(coord) == level * scale else None
        return da.sel({level_name: level * scale}, drop=True)
    except Exception:
        return None


def summarize_gph(gph: np.ndarray) -> str:
    parts = []
    for level, arr in zip(ERA5_LEVELS_HPA, gph.astype("float32")):
        parts.append(f"{level}hPa mean={np.nanmean(arr):.1f}m std={np.nanstd(arr):.1f}m min={np.nanmin(arr):.1f}m max={np.nanmax(arr):.1f}m")
    return "Processed ERA5 geopotential-height-like basin crop. " + "; ".join(parts)


def summarize_sst(sst: np.ndarray) -> str:
    finite = np.isfinite(sst)
    favorable = float((sst[finite] > 26.5).mean()) if finite.any() else 0.0
    return f"Processed ERA5 SST basin crop. mean={np.nanmean(sst):.2f}C max={np.nanmax(sst):.2f}C favorable_area_gt_26.5C={favorable:.3f}."


def summarize_image(image: np.ndarray) -> str:
    return f"Processed GridSat IR brightness-temperature basin crop. mean={np.nanmean(image):.2f} min={np.nanmin(image):.2f} max={np.nanmax(image):.2f} std={np.nanstd(image):.2f}."


def summarize_npz_vars(vars_to_save: dict[str, np.ndarray]) -> str:
    parts = []
    for name, arr in vars_to_save.items():
        parts.append(f"{name}: shape={arr.shape} mean={np.nanmean(arr):.3g} min={np.nanmin(arr):.3g} max={np.nanmax(arr):.3g}")
    return "Processed supplemental ERA5 basin crop variables. " + "; ".join(parts)


def write_doc(path: Path, text: str) -> None:
    path.write_text(text + "\n", encoding="utf-8")

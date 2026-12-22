"""Decision-relevant ERA5 retrieval, diagnostics, and numerical revisions."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .api_downloader import ExternalDataDownloader, SupplementalDownloadRequest
from .geo import signed_lon, haversine_km, bearing_deg, destination_point
from .basin_processor import select_level
from .physics import extract_storm_center, apply_confidence_policy, is_blocking_issue


@dataclass
class SupplementalPlan:
    required: bool
    reason: str
    source: list[str]
    era5_pressure_variables: list[str]
    era5_single_variables: list[str]
    gridsat_variables: list[str]


class SupplementalEvidenceAgent:
    """Active evidence acquisition for physics consistency checks.

    This agent is intentionally called from physics nodes, not from the initial
    Data Agent. It only asks for extra data when the first-pass physics audit
    finds an inconsistency or when a stage lacks the physical variables needed
    to support a judgment.
    """

    def __init__(self) -> None:
        self.downloader = ExternalDataDownloader()

    def assess_and_fetch(
        self,
        *,
        stage: str,
        basin: str,
        case: dict[str, Any],
        model_output: dict[str, Any],
        check: dict[str, Any],
    ) -> dict[str, Any]:
        plan = build_plan(stage=stage, case=case, model_output=model_output, check=check)
        result: dict[str, Any] = {
            "required": plan.required,
            "reason": plan.reason,
            "requested_sources": plan.source,
            "requested_era5_pressure_variables": plan.era5_pressure_variables,
            "requested_era5_single_variables": plan.era5_single_variables,
            "requested_gridsat_variables": plan.gridsat_variables,
            "download": {"attempted": False},
            "diagnostics": {},
        }
        if not plan.required:
            return result

        centers = extract_centers(stage, model_output)
        request = SupplementalDownloadRequest(
            time_key=case.get("time_key"),
            basin=basin,
            stage=stage,
            reason=plan.reason,
            centers=centers,
            era5_pressure_variables=plan.era5_pressure_variables,
            era5_single_variables=plan.era5_single_variables,
            gridsat_variables=plan.gridsat_variables,
        )
        download = self.downloader.ensure_supplemental(request)
        result["download"] = download
        result["processed_paths"] = download.get("processed_paths", {})
        result["diagnostics"] = extract_diagnostics(download.get("paths", {}), download.get("processed_paths", {}),
                                                    model_output.get("detections" if stage == "detection" else "storms", []))
        return result

    def fetch_requested(
        self,
        *,
        stage: str,
        basin: str,
        case: dict[str, Any],
        model_output: dict[str, Any],
        request: dict[str, Any],
    ) -> dict[str, Any]:
        """Execute a supplemental-data request proposed by the physics LLM."""
        era5_pressure = list(request.get("era5_pressure_variables") or [])
        era5_single = list(request.get("era5_single_variables") or [])
        ignored_gridsat = list(request.get("gridsat_variables") or [])
        gridsat: list[str] = []
        reason = str(request.get("reason") or "Physics LLM requested supplemental evidence.")
        result: dict[str, Any] = {
            "required": bool(era5_pressure or era5_single),
            "reason": reason,
            "requested_sources": ["era5"] if (era5_pressure or era5_single) else [],
            "requested_era5_pressure_variables": era5_pressure,
            "requested_era5_single_variables": era5_single,
            "requested_gridsat_variables": gridsat,
            "ignored_gridsat_variables": ignored_gridsat,
            "download": {"attempted": False},
            "diagnostics": {},
        }
        if not result["required"]:
            return result

        download_request = SupplementalDownloadRequest(
            time_key=case.get("time_key"),
            basin=basin,
            stage=stage,
            reason=reason,
            centers=extract_centers(stage, model_output),
            era5_pressure_variables=era5_pressure,
            era5_single_variables=era5_single,
            gridsat_variables=gridsat,
        )
        download = self.downloader.ensure_supplemental(download_request)
        result["download"] = download
        result["processed_paths"] = download.get("processed_paths", {})
        result["diagnostics"] = extract_diagnostics(download.get("paths", {}), download.get("processed_paths", {}),
                                                    model_output.get("detections" if stage == "detection" else "storms", []))
        return result


def build_plan(stage: str, case: dict[str, Any], model_output: dict[str, Any], check: dict[str, Any]) -> SupplementalPlan:
    issues = check.get("issues", [])
    has_issues = any(issue_needs_environment_data(item) for item in issues)

    if stage == "detection":
        low_conf = any(float(x.get("confidence", 1.0)) < 0.55 for x in model_output.get("detections", []))
        mid_conf = any(float(x.get("confidence", 1.0)) < 0.75 for x in model_output.get("detections", []))
        missing_structural_evidence = bool(model_output.get("detections")) and not evidence_mentions(model_output, ["vortic", "low", "cyclonic", "rotation"])
        required = has_issues or low_conf or (mid_conf and missing_structural_evidence)
        reason = "Need ERA5 low-level circulation and environmental diagnostics for detection consistency."
        return SupplementalPlan(
            required=required,
            reason=reason,
            source=["era5"] if required else [],
            era5_pressure_variables=["u_component_of_wind", "v_component_of_wind", "vorticity", "divergence", "geopotential"],
            era5_single_variables=["mean_sea_level_pressure", "10m_u_component_of_wind", "10m_v_component_of_wind"],
            gridsat_variables=[],
        )

    if stage == "intensity":
        storms = model_output.get("storms", [])
        strong_change = any(
            abs(float(s.get("forecast_24h_intensity", {}).get("vmax_kt", 0)) - float(s.get("current_intensity", {}).get("vmax_kt", 0))) >= 20
            for s in storms
        )
        low_conf = any(float(s.get("current_intensity", {}).get("confidence", 1.0)) < 0.6 for s in storms)
        required = has_issues or strong_change or low_conf
        reason = "Need vertical wind shear, low-level vorticity, and upper divergence to audit intensity change."
        return SupplementalPlan(
            required=required,
            reason=reason,
            source=["era5"] if required else [],
            era5_pressure_variables=["u_component_of_wind", "v_component_of_wind", "vorticity", "divergence", "vertical_velocity", "geopotential"],
            era5_single_variables=["mean_sea_level_pressure", "sea_surface_temperature"],
            gridsat_variables=[],
        )

    if stage == "track":
        low_conf = any(float(s.get("confidence", 1.0)) < 0.6 for s in model_output.get("storms", []))
        no_history = len(case.get("history", [])) < 2
        required = has_issues or low_conf or no_history
        reason = "Need steering-flow diagnostics from ERA5 to audit the 24h track forecast."
        return SupplementalPlan(
            required=required,
            reason=reason,
            source=["era5"] if required else [],
            era5_pressure_variables=["u_component_of_wind", "v_component_of_wind", "geopotential", "vorticity"],
            era5_single_variables=["mean_sea_level_pressure"],
            gridsat_variables=[],
        )

    return SupplementalPlan(False, "No supplemental data required.", [], [], [], [])


def evidence_mentions(model_output: dict[str, Any], needles: list[str]) -> bool:
    text = str(model_output).lower()
    return any(x in text for x in needles)


def issue_needs_environment_data(item: dict[str, Any]) -> bool:
    issue_type = str(item.get("type") or "").lower()
    if issue_type.startswith("reasoning_"):
        return False
    severity = str(item.get("severity") or "").lower()
    return severity in {"medium", "high"} or issue_type in {
        "center_lat_out_of_range",
        "center_outside_basin",
        "duplicate_center",
        "intensification_without_warm_sst",
        "intensification_with_marginal_sst",
        "unexplained_rapid_intensification",
        "track_speed_too_high",
        "equator_crossing_unlikely",
        "forecast_center_outside_basin",
    }


def extract_centers(stage: str, model_output: dict[str, Any]) -> list[dict[str, float]]:
    centers = []
    if stage == "detection":
        for det in model_output.get("detections", []):
            if det.get("center_lat") is not None and det.get("center_lon") is not None:
                centers.append({"lat": float(det["center_lat"]), "lon": float(det["center_lon"])})
    else:
        for storm in model_output.get("storms", []):
            center = storm.get("center") or storm.get("current_center") or {}
            if center.get("lat") is not None and center.get("lon") is not None:
                centers.append({"lat": float(center["lat"]), "lon": float(center["lon"])})
    return centers


def extract_diagnostics(paths: dict[str, str], processed_paths: dict[str, str] | None = None, storms=()) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    processed_paths = processed_paths or {}
    if processed_paths:
        diagnostics["processed_artifacts"] = processed_paths
    era5_path = paths.get("era5_pressure")
    if era5_path:
        diagnostics["era5_pressure"] = extract_era5_pressure_diagnostics(era5_path, storms)
    single_path = paths.get("era5_single")
    if single_path:
        diagnostics["era5_single"] = extract_era5_single_diagnostics(single_path)
    gridsat_path = paths.get("gridsat")
    if gridsat_path:
        diagnostics["gridsat"] = extract_gridsat_diagnostics(gridsat_path)
    return diagnostics


def extract_era5_pressure_diagnostics(path: str, storms=()) -> dict[str, Any]:
    try:
        import xarray as xr
    except Exception as exc:
        return {"available": False, "error": f"xarray unavailable: {exc}"}
    try:
        with xr.open_dataset(path) as ds:
            return {"available": True, "path": path, "variables": list(ds.data_vars),
                    "by_storm": pressure_by_storm(ds, storms)}
    except Exception as exc:
        return {"available": False, "path": path, "error": str(exc)}


def extract_era5_single_diagnostics(path: str) -> dict[str, Any]:
    try:
        import xarray as xr
    except Exception as exc:
        return {"available": False, "error": f"xarray unavailable: {exc}"}
    try:
        ds = xr.open_dataset(path)
        out: dict[str, Any] = {"available": True, "path": path, "variables": list(ds.data_vars)}
        for name in ["msl", "mean_sea_level_pressure", "sst", "sea_surface_temperature"]:
            if name in ds:
                out[name] = stats_da(ds[name])
        return out
    except Exception as exc:
        return {"available": False, "path": path, "error": str(exc)}


def extract_gridsat_diagnostics(path: str) -> dict[str, Any]:
    try:
        import xarray as xr
    except Exception as exc:
        return {"available": False, "error": f"xarray unavailable: {exc}"}
    try:
        ds = xr.open_dataset(path)
        out = {"available": True, "path": path, "variables": list(ds.data_vars)}
        for name in ["irwin_cdr", "irwin_vza_adj", "ch4", "ir_brightness_temperature"]:
            if name in ds:
                out[name] = stats_da(ds[name])
        return out
    except Exception as exc:
        return {"available": False, "path": path, "error": str(exc)}


def apply_supplemental_revision(stage: str, check: dict[str, Any], supplemental: dict[str, Any]) -> dict[str, Any]:
    revised = deepcopy(check)
    diagnostics = supplemental.get("diagnostics", {})
    pressure = diagnostics.get("era5_pressure", {})
    if not pressure.get("available"):
        revised["supplemental_evidence"] = supplemental
        return revised

    before_output = deepcopy(revised.get("corrected_output", {}))
    if stage == "intensity":
        revised = revise_intensity_with_shear(revised, pressure)
    elif stage == "track":
        revised = revise_track_with_steering(revised, pressure)
    elif stage == "detection":
        revised = revise_detection_with_vorticity(revised, pressure)
    basis = revised.setdefault("physics_basis", {})
    basis["supplemental_before_after"] = {
        "before": compact_output_for_supplemental(stage, before_output),
        "after": compact_output_for_supplemental(stage, revised.get("corrected_output", {})),
    }
    apply_confidence_policy(stage, before_output, revised.get("corrected_output", {}), revised.setdefault("issues", []), basis)
    revised["revisions"] = [str(x.get("description", x)) for x in revised.get("issues", []) if isinstance(x, dict)]
    revised["passed"] = not any(is_blocking_issue(x) for x in revised.get("issues", []))
    revised["supplemental_evidence"] = supplemental
    return revised


def revise_intensity_with_shear(check: dict[str, Any], pressure: dict[str, Any]) -> dict[str, Any]:
    corrected = check.get("corrected_output", {})
    for storm in corrected.get("storms", []):
        local = pressure.get("by_storm", {}).get(storm.get("storm_id"), {})
        shear = local.get("shear_200_850_ms")
        vort = local.get("vorticity_850_max_abs_s-1")
        upper_div = local.get("divergence_200_s-1")
        cur = storm.get("current_intensity", {})
        fc = storm.get("forecast_24h_intensity", {})
        delta = float(fc.get("vmax_kt", 0)) - float(cur.get("vmax_kt", 0))
        if shear is not None and shear >= 20.0 and delta > 0.0:
            fc["vmax_kt"] = round(float(cur.get("vmax_kt", 0)), 1)
            fc["confidence"] = min(float(fc.get("confidence", 0.5)), 0.45)
            check.setdefault("issues", []).append({"type": "very_high_shear_blocks_intensification", "severity": "high", "description": "ERA5 200-850 hPa shear is very high; removed 24h intensification and lowered forecast confidence."})
            check.setdefault("revisions", []).append("Removed 24h intensification under very high supplemental ERA5 vertical wind shear.")
        elif shear is not None and shear >= 15.0 and delta > 5.0:
            fc["vmax_kt"] = round(float(cur.get("vmax_kt", 0)) + 5.0, 1)
            fc["confidence"] = min(float(fc.get("confidence", 0.5)), 0.55)
            check.setdefault("issues", []).append({"type": "high_shear_limits_intensification", "severity": "high", "description": "ERA5 200-850 hPa shear is high; capped 24h intensification."})
            check.setdefault("revisions", []).append("Capped 24h intensification using supplemental ERA5 vertical wind shear.")
        if upper_div is not None and upper_div <= 0 and delta > 15.0:
            fc["vmax_kt"] = min(float(fc.get("vmax_kt", 0)), round(float(cur.get("vmax_kt", 0)) + 15.0, 1))
            fc["confidence"] = min(float(fc.get("confidence", 0.5)), 0.6)
            check.setdefault("issues", []).append({"type": "weak_upper_divergence_limits_intensification", "severity": "medium", "description": "ERA5 upper-level divergence does not support rapid strengthening; capped 24h intensification."})
        if vort is not None and vort < 1e-5:
            cur["confidence"] = min(float(cur.get("confidence", 0.5)), 0.55)
            check.setdefault("issues", []).append({"type": "weak_low_level_vorticity", "severity": "medium", "description": "ERA5 low-level vorticity is weak; reduced intensity confidence."})
    return check


def pressure_by_storm(ds, storms):
    """Summarize exact-level fields in geodesic neighborhoods of each center."""
    import numpy as np

    lat = first_present_coord(ds, ["latitude", "lat"])
    lon = first_present_coord(ds, ["longitude", "lon"])
    level = first_present_coord(ds, ["pressure_level", "level", "isobaricInhPa"])
    if not level or not lat or not lon or lat not in ds.coords or lon not in ds.coords:
        return {}

    def field(names, hpa):
        name = first_present(ds, names)
        if not name:
            return None
        da = select_level(ds[name], level, hpa)
        if da is None or not {lat, lon}.issubset(da.dims):
            return None
        other = [k for k in da.dims if k not in (lat, lon)]
        if any(da.sizes[k] != 1 for k in other):
            return None
        return da.squeeze(other, drop=True) if other else da

    winds = {p: (field(["u", "u_component_of_wind"], p),
                 field(["v", "v_component_of_wind"], p)) for p in (200, 500, 850)}
    vort = field(["vo", "vorticity"], 850)
    div = field(["d", "divergence"], 200)
    shear = None
    u1, v1 = winds[200]
    u2, v2 = winds[850]
    if all(x is not None for x in (u1, v1, u2, v2)):
        shear = np.hypot(u1 - u2, v1 - v2)
    result = {}
    for storm in storms:
        sid = storm.get("storm_id")
        center = extract_storm_center(storm)
        if not sid or not center:
            continue
        if sid in result:
            raise ValueError(f"Duplicate storm ID: {sid}")
        y, x = center["lat"], center["lon"]
        h = (np.sin(np.radians(ds[lat] - y) / 2) ** 2
             + np.cos(np.radians(y)) * np.cos(np.radians(ds[lat]))
             * np.sin(np.radians(ds[lon] - x) / 2) ** 2)
        distance = 12742 * np.arcsin(np.sqrt(h.clip(0, 1)))
        local = {}
        u, v = winds[500]
        if u is not None and v is not None:
            mask = (distance <= 250) & np.isfinite(u) & np.isfinite(v)
            if bool(mask.any()):
                local["steering_500"] = {"u_mean_ms": float(u.where(mask).mean()),
                                         "v_mean_ms": float(v.where(mask).mean())}
        for key, da, radius in (("shear_200_850_ms", shear, 500),
                                ("vorticity_850_max_abs_s-1", vort, 150),
                                ("divergence_200_s-1", div, 250)):
            if da is None:
                continue
            mask = (distance <= radius) & np.isfinite(da)
            if bool(mask.any()):
                data = da.where(mask)
                local[key] = float(abs(data).max() if da is vort else data.mean())
        result[sid] = local
    return result


def revise_track_with_steering(check, pressure):
    histories = {row["storm_id"]: row.get("history_motion", {})
                 for row in check.get("physics_basis", {}).get("storms", [])
                 if row.get("storm_id")}
    for storm in check.get("corrected_output", {}).get("storms", []):
        sid = storm.get("storm_id")
        flow = pressure.get("by_storm", {}).get(sid, {}).get("steering_500")
        cur, fc = storm.get("current_center"), storm.get("forecast_24h_center")
        if not flow or not cur or not fc:
            continue
        u, v = flow["u_mean_ms"], flow["v_mean_ms"]
        lat, lon = float(cur["lat"]), float(cur["lon"])
        old_lat, old_lon = float(fc["lat"]), float(fc["lon"])
        direction = math.degrees(math.atan2(u, v))
        y, x = destination_point(lat, lon, direction, math.hypot(u, v) * 86.4)
        gap = haversine_km(old_lat, old_lon, y, x)
        bearing = bearing_deg(lat, lon, old_lat, old_lon)
        motion = histories.get(sid, {})
        history = motion.get("bearing_deg") if motion.get("available") else None
        opposed = (history is not None and math.hypot(u, v) > 0
                   and haversine_km(lat, lon, old_lat, old_lon) > 0
                   and all(abs(signed_lon(bearing - angle)) > 90
                           for angle in (direction, float(history))))
        if gap <= 300 and not opposed:
            continue
        weight = track_model_weight(gap)
        fc["lat"] = round(weight * old_lat + (1 - weight) * y, 2)
        fc["lon"] = round(signed_lon(old_lon + (1 - weight) * signed_lon(x - old_lon)), 2)
        storm["steering_blend"] = {"model_weight": weight, "gap_km": round(gap, 2),
                                   "era5_steered_center": {"lat": y, "lon": x}}
        check.setdefault("issues", []).append({
            "type": "steering_disagreement", "severity": "medium",
            "description": f"{sid}: blended forecast with local 500 hPa steering."})
    return check


def revise_detection_with_vorticity(check: dict[str, Any], pressure: dict[str, Any]) -> dict[str, Any]:
    corrected = check.get("corrected_output", {})
    for det in corrected.get("detections", []):
        local = pressure.get("by_storm", {}).get(det.get("storm_id"), {})
        vort = local.get("vorticity_850_max_abs_s-1")
        if vort is not None and vort < 1e-5:
            det["confidence"] = min(float(det.get("confidence", 0.5)), 0.55)
            check.setdefault("issues", []).append({"type": "weak_low_level_vorticity", "severity": "medium", "description": "ERA5 low-level vorticity is weak near candidate center; reduced detection confidence."})
    return check


def track_model_weight(gap_km: float) -> float:
    return max(0.20, 0.75 * 300.0 / max(300.0, gap_km))


def compact_output_for_supplemental(stage: str, output: dict[str, Any]) -> dict[str, Any]:
    if stage == "detection":
        return {
            "tc_count": output.get("tc_count"),
            "detections": [
                {
                    "storm_id": x.get("storm_id"),
                    "center_lat": x.get("center_lat"),
                    "center_lon": x.get("center_lon"),
                    "confidence": x.get("confidence"),
                }
                for x in output.get("detections", [])
            ],
        }
    if stage == "intensity":
        return {
            "storms": [
                {
                    "storm_id": x.get("storm_id"),
                    "current_vmax_kt": x.get("current_intensity", {}).get("vmax_kt"),
                    "current_confidence": x.get("current_intensity", {}).get("confidence"),
                    "forecast_24h_vmax_kt": x.get("forecast_24h_intensity", {}).get("vmax_kt"),
                    "forecast_24h_confidence": x.get("forecast_24h_intensity", {}).get("confidence"),
                }
                for x in output.get("storms", [])
            ],
        }
    return {
        "storms": [
            {
                "storm_id": x.get("storm_id"),
                "current_center": x.get("current_center"),
                "forecast_24h_center": x.get("forecast_24h_center"),
                "confidence": x.get("confidence"),
            }
            for x in output.get("storms", [])
        ],
    }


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


def stats_da(da: Any) -> dict[str, float]:
    values = da.squeeze()
    return {
        "mean": float(values.mean(skipna=True)),
        "min": float(values.min(skipna=True)),
        "max": float(values.max(skipna=True)),
        "max_abs": float(abs(values).max(skipna=True)),
    }

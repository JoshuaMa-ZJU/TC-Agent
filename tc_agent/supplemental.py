"""Decision-relevant ERA5 retrieval, diagnostics, and numerical revisions."""

from __future__ import annotations

import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .api_downloader import ExternalDataDownloader, SupplementalDownloadRequest
from .geo import signed_lon
from .physics import apply_confidence_policy, is_blocking_issue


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
        result["diagnostics"] = extract_diagnostics(download.get("paths", {}), download.get("processed_paths", {}))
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
        result["diagnostics"] = extract_diagnostics(download.get("paths", {}), download.get("processed_paths", {}))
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


def extract_diagnostics(paths: dict[str, str], processed_paths: dict[str, str] | None = None) -> dict[str, Any]:
    diagnostics: dict[str, Any] = {}
    processed_paths = processed_paths or {}
    if processed_paths:
        diagnostics["processed_artifacts"] = processed_paths
    era5_path = paths.get("era5_pressure")
    if era5_path:
        diagnostics["era5_pressure"] = extract_era5_pressure_diagnostics(era5_path)
    single_path = paths.get("era5_single")
    if single_path:
        diagnostics["era5_single"] = extract_era5_single_diagnostics(single_path)
    gridsat_path = paths.get("gridsat")
    if gridsat_path:
        diagnostics["gridsat"] = extract_gridsat_diagnostics(gridsat_path)
    return diagnostics


def extract_era5_pressure_diagnostics(path: str) -> dict[str, Any]:
    try:
        import xarray as xr
    except Exception as exc:
        return {"available": False, "error": f"xarray unavailable: {exc}"}
    try:
        ds = xr.open_dataset(path)
        out: dict[str, Any] = {"available": True, "path": path, "variables": list(ds.data_vars)}
        u_name = first_present(ds, ["u", "u_component_of_wind"])
        v_name = first_present(ds, ["v", "v_component_of_wind"])
        level_name = first_present_coord(ds, ["pressure_level", "level", "isobaricInhPa"])
        if u_name and v_name and level_name:
            u200, v200 = select_level(ds[u_name], level_name, 200), select_level(ds[v_name], level_name, 200)
            u850, v850 = select_level(ds[u_name], level_name, 850), select_level(ds[v_name], level_name, 850)
            if u200 is not None and v200 is not None and u850 is not None and v850 is not None:
                shear = ((u200 - u850) ** 2 + (v200 - v850) ** 2) ** 0.5
                out["vertical_wind_shear_200_850_ms"] = stats_da(shear)
            u500, v500 = select_level(ds[u_name], level_name, 500), select_level(ds[v_name], level_name, 500)
            if u500 is not None and v500 is not None:
                out["steering_flow_500"] = {"u_mean_ms": float(u500.mean(skipna=True)), "v_mean_ms": float(v500.mean(skipna=True))}
        vort_name = first_present(ds, ["vo", "vorticity"])
        if vort_name and level_name:
            vo850 = select_level(ds[vort_name], level_name, 850)
            if vo850 is not None:
                out["low_level_vorticity_850_s-1"] = stats_da(vo850)
        div_name = first_present(ds, ["d", "divergence"])
        if div_name and level_name:
            d200 = select_level(ds[div_name], level_name, 200)
            if d200 is not None:
                out["upper_divergence_200_s-1"] = stats_da(d200)
        return out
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
    shear = pressure.get("vertical_wind_shear_200_850_ms", {}).get("mean")
    vort = pressure.get("low_level_vorticity_850_s-1", {}).get("max_abs")
    upper_div = pressure.get("upper_divergence_200_s-1", {}).get("mean")
    if shear is None:
        return check
    for storm in corrected.get("storms", []):
        cur = storm.get("current_intensity", {})
        fc = storm.get("forecast_24h_intensity", {})
        delta = float(fc.get("vmax_kt", 0)) - float(cur.get("vmax_kt", 0))
        if shear >= 20.0 and delta > 0.0:
            fc["vmax_kt"] = round(float(cur.get("vmax_kt", 0)), 1)
            fc["confidence"] = min(float(fc.get("confidence", 0.5)), 0.45)
            fc["uncertainty_kt"] = max(float(fc.get("uncertainty_kt", 0.0) or 0.0), 20.0)
            check.setdefault("issues", []).append({"type": "very_high_shear_blocks_intensification", "severity": "high", "description": "ERA5 200-850 hPa shear is very high; removed 24h intensification and lowered forecast confidence."})
            check.setdefault("revisions", []).append("Removed 24h intensification under very high supplemental ERA5 vertical wind shear.")
        elif shear >= 15.0 and delta > 5.0:
            fc["vmax_kt"] = round(float(cur.get("vmax_kt", 0)) + 5.0, 1)
            fc["confidence"] = min(float(fc.get("confidence", 0.5)), 0.55)
            fc["uncertainty_kt"] = max(float(fc.get("uncertainty_kt", 0.0) or 0.0), 15.0)
            check.setdefault("issues", []).append({"type": "high_shear_limits_intensification", "severity": "high", "description": "ERA5 200-850 hPa shear is high; capped 24h intensification."})
            check.setdefault("revisions", []).append("Capped 24h intensification using supplemental ERA5 vertical wind shear.")
        if upper_div is not None and upper_div <= 0 and delta > 15.0:
            fc["vmax_kt"] = min(float(fc.get("vmax_kt", 0)), round(float(cur.get("vmax_kt", 0)) + 15.0, 1))
            fc["confidence"] = min(float(fc.get("confidence", 0.5)), 0.6)
            fc["uncertainty_kt"] = max(float(fc.get("uncertainty_kt", 0.0) or 0.0), 15.0)
            check.setdefault("issues", []).append({"type": "weak_upper_divergence_limits_intensification", "severity": "medium", "description": "ERA5 upper-level divergence does not support rapid strengthening; capped 24h intensification and increased uncertainty."})
        if vort is not None and vort < 1e-5:
            cur["confidence"] = min(float(cur.get("confidence", 0.5)), 0.55)
            cur["uncertainty_kt"] = max(float(cur.get("uncertainty_kt", 0.0) or 0.0), 15.0)
            check.setdefault("issues", []).append({"type": "weak_low_level_vorticity", "severity": "medium", "description": "ERA5 low-level vorticity is weak; reduced intensity confidence."})
    return check


def revise_track_with_steering(check: dict[str, Any], pressure: dict[str, Any]) -> dict[str, Any]:
    corrected = check.get("corrected_output", {})
    steering = pressure.get("steering_flow_500", {})
    u = steering.get("u_mean_ms")
    v = steering.get("v_mean_ms")
    if u is None or v is None:
        return check
    for storm in corrected.get("storms", []):
        cur = storm.get("current_center", {})
        fc = storm.get("forecast_24h_center", {})
        if not cur or not fc:
            continue
        lat = float(cur.get("lat"))
                                                                
        dlat = (float(v) * 86400.0) / 111000.0
        denom = max(25000.0, 111000.0 * math.cos(math.radians(lat)))
        dlon = (float(u) * 86400.0) / denom
        steered_lat = lat + dlat
        steered_lon = signed_lon(float(cur.get("lon")) + dlon)
        old_lat, old_lon = float(fc.get("lat")), float(fc.get("lon"))
        model_weight = track_model_weight(storm, check.get("issues", []))
        steering_weight = 1.0 - model_weight
        fc["lat"] = round(model_weight * old_lat + steering_weight * steered_lat, 2)
        fc["lon"] = round(signed_lon(model_weight * old_lon + steering_weight * steered_lon), 2)
        storm["steering_blend"] = {
            "model_weight": round(model_weight, 2),
            "era5_500hpa_steering_weight": round(steering_weight, 2),
            "era5_steered_center": {"lat": round(steered_lat, 2), "lon": round(steered_lon, 2)},
        }
        if steering_weight >= 0.5:
            storm["confidence"] = min(float(storm.get("confidence", 0.5)), 0.65)
            storm["uncertainty_km"] = max(float(storm.get("uncertainty_km", 0.0) or 0.0), 300.0)
            check.setdefault("issues", []).append({"type": "track_forecast_reweighted_to_era5_steering", "severity": "medium", "description": "Track forecast was strongly reweighted toward ERA5 500 hPa steering because confidence or motion consistency was limited."})
    check.setdefault("revisions", []).append("Blended 24h track forecast with supplemental ERA5 500 hPa steering flow using confidence-aware weights.")
    return check


def revise_detection_with_vorticity(check: dict[str, Any], pressure: dict[str, Any]) -> dict[str, Any]:
    corrected = check.get("corrected_output", {})
    vort = pressure.get("low_level_vorticity_850_s-1", {}).get("max_abs")
    if vort is None:
        return check
    for det in corrected.get("detections", []):
        if vort < 1e-5:
            det["confidence"] = min(float(det.get("confidence", 0.5)), 0.55)
            det["uncertainty_km"] = max(float(det.get("uncertainty_km", 0.0) or 0.0), 200.0)
            check.setdefault("issues", []).append({"type": "weak_low_level_vorticity", "severity": "medium", "description": "ERA5 low-level vorticity is weak near candidate center; reduced detection confidence."})
    return check


def track_model_weight(storm: dict[str, Any], issues: list[dict[str, Any]]) -> float:
    try:
        confidence = float(storm.get("confidence", 0.5))
    except Exception:
        confidence = 0.5
    if confidence >= 0.75:
        weight = 0.7
    elif confidence >= 0.6:
        weight = 0.55
    elif confidence >= 0.3:
        weight = 0.35
    else:
        weight = 0.2
    issue_text = " ".join(str(x.get("type", "")) for x in issues)
    if any(key in issue_text for key in ["forecast_motion_opposes_recent_history", "forecast_motion_departs_from_recent_history", "track_speed_too_high"]):
        weight = min(weight, 0.35)
    return max(0.2, min(0.75, weight))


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
                    "uncertainty_km": x.get("uncertainty_km"),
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
                "uncertainty_km": x.get("uncertainty_km"),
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


def select_level(da: Any, level_name: str, level: int) -> Any | None:
    try:
        return da.sel({level_name: level}, method="nearest")
    except Exception:
        return None


def stats_da(da: Any) -> dict[str, float]:
    values = da.squeeze()
    return {
        "mean": float(values.mean(skipna=True)),
        "min": float(values.min(skipna=True)),
        "max": float(values.max(skipna=True)),
        "max_abs": float(abs(values).max(skipna=True)),
    }

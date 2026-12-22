"""Deterministic meteorological checks used before the LLM audit pass."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np

from .time_utils import parse_time
from .geo import BASIN_BOUNDS, bearing_deg, destination_point, haversine_km, in_basin, normalize_lon_360

MAX_24H_TRANSLATION_KM = 1800.0
GPH_500_INDEX = 3


def check_detection(basin: str, result: dict[str, Any], case: dict[str, Any] | None = None) -> dict[str, Any]:
    original = deepcopy(result)
    corrected = deepcopy(result)
    issues = []
    adjusted = []
    case = case or {}
    basis = {
        "rules": [
            "latitude_search_bounds",
            "broad_basin_bounds",
            "duplicate_center_distance_lt_80km",
            "local_satellite_sst_gph500_support",
        ],
        "basin": basin,
        "input_center_count": len(corrected.get("detections", [])),
        "checked_centers": [],
    }
    for det in corrected.get("detections", []):
        lat = float(det.get("center_lat", 999))
        lon = float(det.get("center_lon", 999))
        basis["checked_centers"].append({"lat": lat, "lon": lon, "in_basin": in_basin(lat, lon, basin)})
        if not (-60 <= lat <= 65):
            issues.append(issue("center_lat_out_of_range", "high", f"Latitude {lat} is outside TC-search bounds."))
            lat = clamp(lat, -60.0, 65.0)
            det["center_lat"] = lat
        if not in_basin(lat, lon, basin):
            issues.append(issue("center_outside_basin", "medium", f"Center ({lat:.1f},{lon:.1f}) is outside broad {basin} bounds."))
            lat, lon = clip_center_to_basin(lat, lon, basin)
            det["center_lat"], det["center_lon"] = round(lat, 2), round(lon, 2)
        local = local_multimodal_diagnostics(case, basin, lat, lon)
        basis["checked_centers"][-1]["local_multimodal"] = local
        if local.get("available"):
            cold_support = local.get("satellite", {}).get("cold_cloud_support")
            sst_support = local.get("sst", {}).get("support_category")
            gph_support = local.get("gph500", {}).get("low_height_support")
            supportive = sum(bool(x) for x in [cold_support, sst_support in {"moderate", "strong"}, gph_support])
            if supportive < 2:
                issues.append(issue("weak_local_multimodal_support", "high", "Fewer than two local modalities support this candidate."))
                continue
        for prev in adjusted:
            if haversine_km(lat, lon, prev["center_lat"], prev["center_lon"]) < 80:
                issues.append(issue("duplicate_center", "medium", "Merged two centers representing the same circulation within 80 km."))
                if numeric_confidence(det.get("confidence")) > numeric_confidence(prev.get("confidence")):
                    prev.clear()
                    prev.update(det)
                break
        else:
            adjusted.append(det)
    corrected["detections"] = adjusted
    corrected["tc_count"] = len(adjusted)
    basis["output_center_count"] = len(adjusted)
    apply_confidence_policy("detection", original, corrected, issues, basis)
    audit_reasoning(
        "detection",
        corrected,
        issues,
        basis,
        required_terms=["satellite", "sst", "gph"],
        physical_terms=["candidate", "center", "convection", "low", "uncertainty"],
    )
    return report("detection", corrected, issues, basis)


def check_intensity(basin: str, case: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    original = deepcopy(result)
    corrected = deepcopy(result)
    issues = []
    sst = case.get("features", {}).get("sst", {})
    has_sst_feature = "favorable_fraction_gt_26_5c" in sst
    favorable = float(sst.get("favorable_fraction_gt_26_5c", 0.0)) if has_sst_feature else None
    basis = {
        "rules": [
            "vmax_range_0_180kt",
            "local_sst_support_for_intensification",
            "local_500hpa_gph_context",
            "sst_conditioned_intensity_limit",
        ],
        "basin": basin,
        "sst_favorable_fraction_gt_26_5c": favorable,
        "sst_feature_available": has_sst_feature,
        "gph_level_used_hpa": 500,
        "storms": [],
    }
    for storm in corrected.get("storms", []):
        cur = storm.get("current_intensity", {})
        fc = storm.get("forecast_24h_intensity", {})
        for block_name, block in [("current", cur), ("forecast_24h", fc)]:
            vmax = clamp(float(block.get("vmax_kt", 25.0)), 0.0, 180.0)
            if vmax != block.get("vmax_kt"):
                issues.append(issue("vmax_out_of_range", "high", f"Clamped {block_name} vmax to physical range."))
            block["vmax_kt"] = round(vmax, 1)
        delta = fc["vmax_kt"] - cur["vmax_kt"]
        center = extract_storm_center(storm)
        local = local_multimodal_diagnostics(case, basin, center.get("lat"), center.get("lon")) if center else {"available": False}
        local_sst = local.get("sst", {})
        support_category = local_sst.get("support_category")
        local_mean_sst = local_sst.get("mean_c")
        local_favorable = local_sst.get("fraction_gt_26_5c")
        if support_category == "weak" and delta > 5:
            fc["vmax_kt"] = round(cur["vmax_kt"] + 5, 1)
            issues.append(issue("intensification_without_local_warm_sst", "high", "Capped 24h intensification because local SST near the storm is below tropical-cyclone support thresholds."))
        elif support_category == "marginal" and delta > 15:
            fc["vmax_kt"] = round(cur["vmax_kt"] + 15, 1)
            issues.append(issue("intensification_with_marginal_local_sst", "medium", "Capped 24h intensification because local SST support is marginal."))
        elif support_category == "moderate" and delta > 25:
            fc["vmax_kt"] = round(cur["vmax_kt"] + 25, 1)
            issues.append(issue("large_intensification_with_moderate_local_sst", "low", "Limited large 24h intensification because local SST support is moderate rather than strong."))
        elif support_category is None and favorable is not None and favorable < 0.05 and delta > 5:
            fc["vmax_kt"] = round(cur["vmax_kt"] + 5, 1)
            issues.append(issue("intensification_without_warm_sst", "high", "Capped 24h intensification because basin-crop warm SST support is very limited."))
        elif support_category is None and favorable is not None and favorable < 0.15 and delta > 15:
            fc["vmax_kt"] = round(cur["vmax_kt"] + 15, 1)
            issues.append(issue("intensification_with_marginal_sst", "medium", "Capped 24h intensification because basin-crop SST support is marginal."))
        elif support_category is None and favorable is not None and favorable < 0.35 and delta > 25:
            fc["vmax_kt"] = round(cur["vmax_kt"] + 25, 1)
            issues.append(issue("large_intensification_with_moderate_sst", "low", "Limited large 24h intensification because basin-crop warm SST support is moderate rather than strong."))
        delta = fc["vmax_kt"] - cur["vmax_kt"]
        if support_category == "strong" and delta > 35:
            fc["vmax_kt"] = round(cur["vmax_kt"] + 35, 1)
            issues.append(issue("sst_strengthening_limit", "medium", "Capped 24h intensity increase at 35 kt."))
        if local_mean_sst is not None and local_mean_sst < 25.0 and cur.get("vmax_kt", 0) >= 64:
            cur["confidence"] = min(float(cur.get("confidence", 0.5)), 0.55)
            fc["confidence"] = min(float(fc.get("confidence", 0.5)), 0.55)
            issues.append(issue("major_intensity_over_cool_local_sst", "medium", "Local SST is cool for a strong cyclone; reduced intensity confidence."))
        basis["storms"].append(
            {
                "sid_hint": storm.get("sid_hint"),
                "current_vmax_kt": cur.get("vmax_kt"),
                "forecast_24h_vmax_kt": fc.get("vmax_kt"),
                "delta_vmax_kt": round(fc.get("vmax_kt", 0) - cur.get("vmax_kt", 0), 1),
                "center": center,
                "local_sst_mean_c": local_mean_sst,
                "local_sst_fraction_gt_26_5c": local_favorable,
                "local_sst_support_category": support_category,
                "local_gph500": local.get("gph500", {}),
            }
        )
    apply_confidence_policy("intensity", original, corrected, issues, basis)
    audit_reasoning(
        "intensity",
        corrected,
        issues,
        basis,
        required_terms=["satellite", "sst", "gph"],
        physical_terms=["intensity", "vmax", "trend", "confidence", "strength"],
    )
    return report("intensity", corrected, issues, basis)


def check_track(basin: str, result: dict[str, Any], case: dict[str, Any] | None = None) -> dict[str, Any]:
    original = deepcopy(result)
    corrected = deepcopy(result)
    issues = []
    case = case or {}
    basis = {
        "rules": [
            "max_24h_translation_1800km",
            "abrupt_cross_equator_limit",
            "broad_basin_bounds",
            "history_motion_consistency",
            "local_500hpa_gph_context",
        ],
        "basin": basin,
        "gph_level_used_hpa": 500,
        "storms": [],
    }
    motion = history_motion_diagnostics(case, basin, corrected.get("storms", []))
    for storm in corrected.get("storms", []):
        cur = storm.get("current_center", {})
        fc = storm.get("forecast_24h_center", {})
        if not cur or not fc:
            continue
        lat1, lon1 = float(cur["lat"]), float(cur["lon"])
        lat2, lon2 = float(fc["lat"]), float(fc["lon"])
        dist = haversine_km(lat1, lon1, lat2, lon2)
        if dist > MAX_24H_TRANSLATION_KM:
            limited_lat, limited_lon = destination_point(
                lat1,
                lon1,
                bearing_deg(lat1, lon1, lat2, lon2),
                MAX_24H_TRANSLATION_KM,
            )
            fc["lat"], fc["lon"] = round(limited_lat, 2), round(limited_lon, 2)
            issues.append(issue("track_speed_too_high", "high", "Reduced 24h displacement to a physically plausible translation speed."))
        if lat1 * lat2 < 0 and abs(lat1) > 2:
            fc["lat"] = round(0.5 if lat1 > 0 else -0.5, 2)
            issues.append(issue("equator_crossing_unlikely", "medium", "Limited abrupt cross-equatorial forecast displacement."))
        if not in_basin(float(fc["lat"]), float(fc["lon"]), basin):
            bounded_lat, bounded_lon = clip_center_to_basin(float(fc["lat"]), float(fc["lon"]), basin)
            fc["lat"], fc["lon"] = round(bounded_lat, 2), round(bounded_lon, 2)
            issues.append(issue("forecast_center_outside_basin", "medium", f"Moved the forecast endpoint to the nearest admissible point in {basin}."))
        predicted_bearing = bearing_deg(lat1, lon1, float(fc["lat"]), float(fc["lon"]))
        history_motion = motion.get(storm.get("storm_id"), {"available": False})
        if history_motion.get("available") and dist > 150:
            angle_diff = angular_difference(predicted_bearing, float(history_motion["bearing_deg"]))
            speed_ratio = dist / max(float(history_motion["persistence_24h_km"]), 1.0)
            if angle_diff > 120 and speed_ratio > 0.6:
                storm["confidence"] = min(float(storm.get("confidence", 0.5)), 0.55)
                issues.append(issue("forecast_motion_opposes_recent_history", "medium", "Forecast motion strongly opposes the estimated recent motion; reduced confidence."))
            elif angle_diff > 80 and speed_ratio > 1.5:
                storm["confidence"] = min(float(storm.get("confidence", 0.5)), 0.65)
                issues.append(issue("forecast_motion_departs_from_recent_history", "low", "Forecast motion departs from recent history while moving faster than persistence; reduced confidence."))
        local = local_multimodal_diagnostics(case, basin, lat1, lon1)
        basis["storms"].append(
            {
                "storm_id": storm.get("storm_id"),
                "sid_hint": storm.get("sid_hint"),
                "current_center": cur,
                "forecast_24h_center": fc,
                "translation_distance_km": round(haversine_km(lat1, lon1, float(fc["lat"]), float(fc["lon"])), 1),
                "translation_bearing_deg": round(predicted_bearing, 1),
                "history_motion": history_motion,
                "local_gph500": local.get("gph500", {}),
                "forecast_in_basin": in_basin(float(fc["lat"]), float(fc["lon"]), basin),
            }
        )
    apply_confidence_policy("track", original, corrected, issues, basis)
    audit_reasoning(
        "track",
        corrected,
        issues,
        basis,
        required_terms=["satellite", "sst", "gph"],
        physical_terms=["track", "motion", "steering", "forecast", "uncertainty"],
    )
    return report("track", corrected, issues, basis)


def local_multimodal_diagnostics(case: dict[str, Any], basin: str, lat: Any, lon: Any, *, radius_px: int = 6) -> dict[str, Any]:
    center = coerce_center(lat, lon)
    if center is None:
        return {"available": False, "reason": "missing_center"}
    arrays = load_case_arrays(case)
    diagnostics: dict[str, Any] = {"available": False, "center": center}
    if arrays.get("image") is not None:
        diagnostics["satellite"] = satellite_local_diagnostics(arrays["image"], basin, center["lat"], center["lon"], radius_px=radius_px)
    if arrays.get("sst") is not None:
        diagnostics["sst"] = sst_local_diagnostics(arrays["sst"], basin, center["lat"], center["lon"], radius_px=radius_px)
    if arrays.get("gph500") is not None:
        diagnostics["gph500"] = gph500_local_diagnostics(arrays["gph500"], basin, center["lat"], center["lon"], radius_px=radius_px)
    diagnostics["available"] = any(key in diagnostics for key in ("satellite", "sst", "gph500"))
    if not diagnostics["available"]:
        diagnostics["reason"] = "no_local_arrays"
    return diagnostics


def load_case_arrays(case: dict[str, Any]) -> dict[str, np.ndarray | None]:
    paths = case.get("paths", {}) if isinstance(case, dict) else {}
    arrays = case.get("arrays", {}) if isinstance(case, dict) else {}
    image = arrays.get("image")
    sst = arrays.get("sst")
    gph = arrays.get("gph")
    if image is None:
        image = safe_load_image(paths.get("image"))
    if sst is None:
        sst = safe_load_array(paths.get("sst"))
    if gph is None:
        gph = safe_load_array(paths.get("gph"))
    return {"image": image, "sst": sst, "gph500": extract_gph500(gph)}


def safe_load_image(path: str | None) -> np.ndarray | None:
    if not path or not Path(path).exists():
        return None
    try:
        raw = np.load(path, allow_pickle=True)
        if getattr(raw, "shape", None) == ():
            item = raw.item()
            if isinstance(item, dict) and "image" in item:
                return np.asarray(item["image"], dtype="float32")
        return np.asarray(raw, dtype="float32")
    except Exception:
        return None


def safe_load_array(path: str | None) -> np.ndarray | None:
    if not path or not Path(path).exists():
        return None
    try:
        return np.asarray(np.load(path, mmap_mode="r"), dtype="float32")
    except Exception:
        try:
            return np.asarray(np.load(path, allow_pickle=True), dtype="float32")
        except Exception:
            return None


def extract_gph500(gph: np.ndarray | None) -> np.ndarray | None:
    if gph is None:
        return None
    arr = np.asarray(gph, dtype="float32")
    if arr.ndim == 2:
        return arr
    if arr.ndim < 2:
        return None
    if arr.shape[0] > GPH_500_INDEX:
        return arr[GPH_500_INDEX]
    return arr[min(arr.shape[0] - 1, 0)]


def satellite_local_diagnostics(image: np.ndarray, basin: str, lat: float, lon: float, *, radius_px: int) -> dict[str, Any]:
    data = np.asarray(image, dtype="float32")
    window = local_window(data, basin, lat, lon, radius_px)
    if window is None:
        return {"available": False, "reason": "center_outside_array"}
    finite = data[np.isfinite(data)]
    wfinite = window[np.isfinite(window)]
    if finite.size == 0 or wfinite.size == 0:
        return {"available": False, "reason": "no_finite_values"}
    cold_threshold = float(np.nanpercentile(finite, 20))
    local_mean = float(np.nanmean(wfinite))
    cold_fraction = float(np.mean(wfinite <= cold_threshold))
    return {
        "available": True,
        "local_mean": round(local_mean, 3),
        "cold_threshold_p20": round(cold_threshold, 3),
        "cold_fraction_p20": round(cold_fraction, 3),
        "cold_cloud_support": cold_fraction >= 0.25 or local_mean <= float(np.nanpercentile(finite, 30)),
    }


def sst_local_diagnostics(sst: np.ndarray, basin: str, lat: float, lon: float, *, radius_px: int) -> dict[str, Any]:
    data = np.asarray(sst, dtype="float32")
    window = local_window(data, basin, lat, lon, radius_px)
    if window is None:
        return {"available": False, "reason": "center_outside_array"}
    wfinite = window[np.isfinite(window)]
    if wfinite.size == 0:
        return {"available": False, "reason": "no_finite_values"}
    mean_c = float(np.nanmean(wfinite))
    max_c = float(np.nanmax(wfinite))
    frac_26_5 = float(np.mean(wfinite >= 26.5))
    frac_28 = float(np.mean(wfinite >= 28.0))
    if mean_c >= 28.0 or frac_28 >= 0.5:
        category = "strong"
    elif mean_c >= 26.5 or frac_26_5 >= 0.5:
        category = "moderate"
    elif mean_c >= 25.0 or max_c >= 26.5:
        category = "marginal"
    else:
        category = "weak"
    return {
        "available": True,
        "mean_c": round(mean_c, 2),
        "max_c": round(max_c, 2),
        "fraction_gt_26_5c": round(frac_26_5, 3),
        "fraction_gt_28c": round(frac_28, 3),
        "support_category": category,
    }


def gph500_local_diagnostics(gph500: np.ndarray, basin: str, lat: float, lon: float, *, radius_px: int) -> dict[str, Any]:
    data = np.asarray(gph500, dtype="float32")
    window = local_window(data, basin, lat, lon, radius_px)
    if window is None:
        return {"available": False, "reason": "center_outside_array", "level_hpa": 500}
    finite = data[np.isfinite(data)]
    wfinite = window[np.isfinite(window)]
    if finite.size == 0 or wfinite.size == 0:
        return {"available": False, "reason": "no_finite_values", "level_hpa": 500}
    local_mean = float(np.nanmean(wfinite))
    basin_median = float(np.nanmedian(finite))
    p35 = float(np.nanpercentile(finite, 35))
    anomaly_m = local_mean - basin_median
    return {
        "available": True,
        "level_hpa": 500,
        "local_mean_m": round(local_mean, 1),
        "basin_median_m": round(basin_median, 1),
        "local_anomaly_vs_basin_m": round(anomaly_m, 1),
        "low_height_support": bool(local_mean <= p35 or anomaly_m <= -10.0),
    }


def local_window(arr: np.ndarray, basin: str, lat: float, lon: float, radius_px: int) -> np.ndarray | None:
    data = np.asarray(arr)
    if data.ndim != 2:
        return None
    idx = latlon_to_index(data.shape, basin, lat, lon)
    if idx is None:
        return None
    row, col = idx
    r0 = max(0, row - radius_px)
    r1 = min(data.shape[0], row + radius_px + 1)
    c0 = max(0, col - radius_px)
    c1 = min(data.shape[1], col + radius_px + 1)
    return data[r0:r1, c0:c1]


def latlon_to_index(shape: tuple[int, int], basin: str, lat: float, lon: float) -> tuple[int, int] | None:
    bounds = BASIN_BOUNDS.get(basin)
    if not bounds:
        return None
    lat_min, lat_max = bounds["lat"]
    lon_min, lon_max = bounds["lon"]
    lon360 = normalize_lon_360(lon)
    if not (lat_min <= lat <= lat_max and lon_min <= lon360 <= lon_max):
        return None
    nlat, nlon = shape
    if nlat <= 0 or nlon <= 0:
        return None
                                                                                
                                                                             
    row_frac = (lat_max - lat) / max(lat_max - lat_min, 1e-6)
    col_frac = (lon360 - lon_min) / max(lon_max - lon_min, 1e-6)
    row = int(round(clamp(row_frac, 0.0, 1.0) * (nlat - 1)))
    col = int(round(clamp(col_frac, 0.0, 1.0) * (nlon - 1)))
    return row, col


def extract_storm_center(storm: dict[str, Any]) -> dict[str, float] | None:
    for key in ("center", "current_center"):
        center = storm.get(key)
        if isinstance(center, dict):
            coerced = coerce_center(center.get("lat"), center.get("lon"))
            if coerced is not None:
                return coerced
    coerced = coerce_center(storm.get("center_lat"), storm.get("center_lon"))
    if coerced is not None:
        return coerced
    return None


def coerce_center(lat: Any, lon: Any) -> dict[str, float] | None:
    try:
        lat_f = float(lat)
        lon_f = float(lon)
    except Exception:
        return None
    if not np.isfinite(lat_f) or not np.isfinite(lon_f):
        return None
    return {"lat": lat_f, "lon": lon_f}


def history_motion_diagnostics(case, basin, storms):
    """Estimate six-hour displacement from isolated 850 hPa lows, without labels."""
    if not case.get("time_key") or basin not in BASIN_BOUNDS or not storms:
        return {}
    now = parse_time(case["time_key"])
    past = next((row for row in case.get("history", [])
                 if row.get("basin", basin) == basin and row.get("time_key")
                 and (now - parse_time(row["time_key"])).total_seconds() == 21600), None)
    if not past:
        return {}
    gph = (past.get("arrays") or {}).get("gph")
    if gph is None:
        gph = safe_load_array(past.get("paths", {}).get("gph"))
    if gph is None or gph.ndim != 3 or gph.shape[0] != 6:
        return {}
    field = np.asarray(gph[1], dtype=float)
    if min(field.shape) < 3:
        return {}
    windows = np.lib.stride_tricks.sliding_window_view(field, (3, 3))
    mid = field[1:-1, 1:-1]
    low = np.isfinite(mid)
    for i, j in np.ndindex(3, 3):
        if (i, j) != (1, 1):
            low &= mid < windows[:, :, i, j]
    rr, cc = np.nonzero(low)
    south, north = BASIN_BOUNDS[basin]["lat"]
    west, east = BASIN_BOUNDS[basin]["lon"]
    positions = list(zip(np.linspace(north, south, field.shape[0])[rr + 1],
                         np.linspace(west, east, field.shape[1])[cc + 1]))
    candidates = {}
    for storm in storms:
        sid = storm.get("storm_id")
        center = extract_storm_center(storm)
        if not sid or not center:
            continue
        y, x = center["lat"], center["lon"]
        nearby = [(haversine_km(a, b, y, x), a, b) for a, b in positions]
        nearby = [p for p in nearby if p[0] <= MAX_24H_TRANSLATION_KM / 4]
        if len(nearby) != 1:
            continue
        distance, a, b = nearby[0]
        candidates.setdefault((a, b), []).append((sid, {
            "available": True, "source": "previous_850hpa_low",
            "bearing_deg": bearing_deg(a, b, y, x),
            "distance_km": distance, "persistence_24h_km": 4 * distance,
        }))
    return dict(items[0] for items in candidates.values() if len(items) == 1 and items[0][1]["distance_km"] >= 1)


def angular_difference(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def clamp(value: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, value))


def clip_center_to_basin(lat: float, lon: float, basin: str) -> tuple[float, float]:
    """Return the nearest coordinate inside the configured basin rectangle."""

    bounds = BASIN_BOUNDS.get(basin)
    if not bounds:
        return lat, lon
    lat_min, lat_max = bounds["lat"]
    lon_min, lon_max = bounds["lon"]
    return clamp(lat, lat_min, lat_max), clamp(normalize_lon_360(lon), lon_min, lon_max)


def issue(kind: str, severity: str, description: str) -> dict[str, str]:
    return {"type": kind, "severity": severity, "description": description}


def audit_reasoning(
    stage: str,
    result: dict[str, Any],
    issues: list[dict[str, str]],
    basis: dict[str, Any],
    *,
    required_terms: list[str],
    physical_terms: list[str],
) -> None:
    raw_reasoning = result.get("reasoning") or ""
    reasoning = json.dumps(raw_reasoning, ensure_ascii=False) if isinstance(raw_reasoning, (dict, list)) else str(raw_reasoning).strip()
    text = reasoning.lower()
    audit = {
        "present": bool(reasoning),
        "length_chars": len(reasoning),
        "mentioned_required_terms": [term for term in required_terms if term in text],
        "mentioned_physical_terms": [term for term in physical_terms if term in text],
    }
    basis["reasoning_audit"] = audit
    if not reasoning:
        issues.append(issue("reasoning_missing", "low", f"{stage} output is missing the required top-level structured reasoning."))
        return
    if len(reasoning) < 80:
        issues.append(issue("reasoning_too_short", "low", f"{stage} reasoning is too short to support a traceable physical audit."))
    if len(audit["mentioned_required_terms"]) < 2:
        issues.append(issue("reasoning_missing_modalities", "low", f"{stage} reasoning does not clearly refer to at least two required input modalities."))
    if not audit["mentioned_physical_terms"]:
        issues.append(issue("reasoning_missing_physics", "low", f"{stage} reasoning does not mention task-relevant physical constraints or quantities."))


def apply_confidence_policy(
    task: str,
    original: dict[str, Any],
    corrected: dict[str, Any],
    issues: list[dict[str, str]],
    basis: dict[str, Any],
) -> None:
    """Route low-confidence outputs into review states.

    Confidence is not used as a hard delete signal here. It controls how
    conservative the downstream workflow should be and makes the final audit
    trace explicit about whether a result is operationally ready or uncertain.
    """
    policy = {
        "high": ">=0.75: normal downstream use",
        "medium": "0.60-0.75: usable with caution",
        "low": "0.30-0.60: retain but request/flag review",
        "very_low": "<0.30: retain only as a low-confidence candidate unless hard physics rules reject it",
    }
    basis["confidence_policy"] = policy

    if task == "detection":
        for det in corrected.get("detections", []):
            conf = numeric_confidence(det.get("confidence"))
            level = confidence_level(conf)
            det["confidence_level"] = level
            if level == "very_low":
                det["operational_status"] = "low_confidence_candidate"
                det["requires_review"] = True

                issues.append(issue("very_low_detection_confidence", "medium", "Detection confidence is very low; retained as a review-only candidate."))
            elif level == "low":
                det["operational_status"] = "uncertain_candidate"
                det["requires_review"] = True

                issues.append(issue("low_detection_confidence", "low", "Detection confidence is low; candidate retained with review flag."))
            elif level == "medium":
                det["operational_status"] = "usable_with_caution"
                det["requires_review"] = False
            else:
                det["operational_status"] = "primary_candidate"
                det["requires_review"] = False

    elif task == "intensity":
        for storm in corrected.get("storms", []):
            cur = storm.get("current_intensity", {})
            fc = storm.get("forecast_24h_intensity", {})
            for block_name, block in [("current", cur), ("forecast_24h", fc)]:
                conf = numeric_confidence(block.get("confidence"))
                level = confidence_level(conf)
                block["confidence_level"] = level
                if level == "very_low":
                    block["requires_review"] = True
                    issues.append(issue(f"very_low_{block_name}_intensity_confidence", "medium", f"{block_name} intensity confidence is very low; retained with review flag."))
                elif level == "low":
                    block["requires_review"] = True
                    issues.append(issue(f"low_{block_name}_intensity_confidence", "low", f"{block_name} intensity confidence is low; review requested."))
                else:
                    block["requires_review"] = False

    elif task == "track":
        for storm in corrected.get("storms", []):
            conf = numeric_confidence(storm.get("confidence"))
            level = confidence_level(conf)
            storm["confidence_level"] = level
            if level == "very_low":
                storm["operational_status"] = "review_only_track"
                storm["requires_review"] = True

                issues.append(issue("very_low_track_confidence", "medium", "Track confidence is very low; forecast retained for review only."))
            elif level == "low":
                storm["operational_status"] = "uncertain_track"
                storm["requires_review"] = True

                issues.append(issue("low_track_confidence", "low", "Track confidence is low; forecast retained with review flag."))
            elif level == "medium":
                storm["operational_status"] = "usable_with_caution"
                storm["requires_review"] = False
            else:
                storm["operational_status"] = "primary_forecast"
                storm["requires_review"] = False

    basis["before_after"] = {
        "before": summarize_task_values(task, original),
        "after": summarize_task_values(task, corrected),
    }
    basis["revision_type"] = infer_revision_type(task, original, corrected, issues)
    basis["decision_tier"] = decision_tier_from_revision(basis["revision_type"], issues)


def numeric_confidence(value: Any) -> float:
    try:
        out = float(value)
    except Exception:
        return 0.5
    if not np.isfinite(out):
        return 0.5
    return float(clamp(out, 0.0, 1.0))


def confidence_level(confidence: float) -> str:
    if confidence < 0.3:
        return "very_low"
    if confidence < 0.6:
        return "low"
    if confidence < 0.75:
        return "medium"
    return "high"



def summarize_task_values(task: str, output: dict[str, Any]) -> dict[str, Any]:
    if task == "detection":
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
    if task == "intensity":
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


def infer_revision_type(task: str, original: dict[str, Any], corrected: dict[str, Any], issues: list[dict[str, str]]) -> str:
    before = summarize_task_values(task, original)
    after = summarize_task_values(task, corrected)
    if before == after and not issues:
        return "none"
    if task == "detection" and before.get("tc_count") != after.get("tc_count"):
        return "candidate_removed_or_merged"
    issue_types = {str(x.get("type") or "") for x in issues}
    if any(x in issue_types for x in {"vmax_out_of_range", "intensification_without_local_warm_sst", "intensification_with_marginal_local_sst", "large_intensification_with_moderate_local_sst", "intensification_without_warm_sst", "intensification_with_marginal_sst", "large_intensification_with_moderate_sst", "sst_strengthening_limit", "very_high_shear_blocks_intensification", "high_shear_limits_intensification", "weak_upper_divergence_limits_intensification", "track_speed_too_high", "equator_crossing_unlikely", "track_forecast_reweighted_to_era5_steering"}):
        return "numeric_corrected"
    if before != after and any("confidence" in str(x) for x in issues):
        return "confidence_adjusted"
    if any(str(x.get("type", "")).startswith("reasoning_") for x in issues):
        return "reasoning_issue_only"
    return "confidence_adjusted" if before != after else "issue_flagged"


def decision_tier_from_revision(revision_type: str, issues: list[dict[str, str]]) -> str:
    if revision_type == "none":
        return "pass"
    if revision_type in {"numeric_corrected", "candidate_removed_or_merged"}:
        return "hard_correct"
    if any(is_blocking_issue(x) for x in issues):
        return "soft_adjust_requires_review"
    return "soft_adjust"


def report(task: str, corrected: dict[str, Any], issues: list[dict[str, str]], physics_basis: dict[str, Any] | None = None) -> dict[str, Any]:
    return {
        "task": task,
        "passed": not any(is_blocking_issue(x) for x in issues),
        "physics_basis": physics_basis or {},
        "issues": issues,
        "revisions": [x["description"] for x in issues],
        "corrected_output": corrected,
    }


def is_blocking_issue(item: dict[str, str]) -> bool:
    issue_type = str(item.get("type") or "")
    severity = str(item.get("severity") or "medium")
    if issue_type.startswith("reasoning_"):
        return False
    return severity in {"medium", "high"}

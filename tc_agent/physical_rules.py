"""Inspectable physical-consistency rules used by the audit workflow.

The catalog mirrors the rule table in the paper appendix.  It is
included in every physics-LLM request so that rule identifiers, thresholds,
and numerical revision directions are explicit rather than hidden in prose.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any


PHYSICAL_RULES: dict[str, list[dict[str, Any]]] = {
    "detection": [
        {
            "id": "basin_domain_validity",
            "check": "Basin-domain validity",
            "trigger": "The center is outside the requested basin or the supported latitude range [-60, 65] degrees.",
            "revision": "Move the center to the nearest in-domain circulation supported by the inputs; remove it if no supported circulation exists.",
            "thresholds": {"latitude_min_deg": -60.0, "latitude_max_deg": 65.0},
        },
        {
            "id": "duplicate_center_separation",
            "check": "Duplicate-center separation",
            "trigger": "Two centers are less than 80 km apart and represent the same cloud-circulation system.",
            "revision": "Merge the pair at the better-supported center and decrease TC count by one.",
            "thresholds": {"minimum_separation_km": 80.0},
        },
        {
            "id": "cloud_center_agreement",
            "check": "Cloud-center agreement",
            "trigger": "The center is more than 150 km from the nearest coherent cloud-rotation center.",
            "revision": "Shift the center toward the cloud-rotation center, bounded by the nearest GPH-supported circulation.",
            "thresholds": {"maximum_offset_km": 150.0},
        },
        {
            "id": "multimodal_storm_support",
            "check": "Multimodal storm support",
            "trigger": "Fewer than two of satellite, SST, and GPH support a TC-like system near the center.",
            "revision": "Remove an unsupported center and decrease TC count; add a missed center only when at least two modalities support the same circulation.",
            "thresholds": {"minimum_supporting_modalities": 2},
        },
        {
            "id": "low_level_circulation_support",
            "check": "Low-level circulation support",
            "trigger": "The nearest 850 hPa vorticity maximum or pressure minimum is over 150 km away, or no closed circulation exists within 300 km.",
            "revision": "Relocate the center to the supported vorticity maximum or pressure minimum; remove it and update TC count when no circulation is found.",
            "thresholds": {"maximum_feature_offset_km": 150.0, "circulation_search_radius_km": 300.0},
        },
    ],
    "intensity": [
        {
            "id": "valid_wind_range",
            "check": "Valid wind range",
            "trigger": "Current or 24-hour maximum wind lies outside 0-180 kt.",
            "revision": "Clamp the affected value to the nearest endpoint of the admissible interval.",
            "thresholds": {"minimum_vmax_kt": 0.0, "maximum_vmax_kt": 180.0},
        },
        {
            "id": "temporal_change_limit",
            "check": "Temporal change limit",
            "trigger": "The 24-hour intensity change exceeds +/-35 kt without corroborating environmental support.",
            "revision": "Clip the forecast change to [-35, +35] kt relative to current intensity.",
            "thresholds": {"maximum_unsupported_change_kt": 35.0},
        },
        {
            "id": "sst_support",
            "check": "SST support",
            "trigger": "Predicted strengthening exceeds the thermodynamic support of local SST.",
            "revision": "Cap strengthening at +5, +15, +25, or +35 kt for SST below 25, 25-26.5, 26.5-28, or at least 28 degrees C.",
            "thresholds": {
                "sst_bins_c": [25.0, 26.5, 28.0],
                "maximum_strengthening_kt": [5.0, 15.0, 25.0, 35.0],
            },
        },
        {
            "id": "vertical_wind_shear",
            "check": "Vertical wind shear",
            "trigger": "Strengthening is predicted under 200-850 hPa shear of 15-20 m/s or at least 20 m/s.",
            "revision": "Cap strengthening at +5 kt for 15-20 m/s shear; under stronger shear, do not allow the forecast to exceed current intensity.",
            "thresholds": {"high_shear_ms": 15.0, "very_high_shear_ms": 20.0},
        },
        {
            "id": "circulation_and_outflow",
            "check": "Circulation and outflow",
            "trigger": "Predicted intensification coincides with weak 850 hPa vorticity or nonpositive 200 hPa divergence.",
            "revision": "Cap strengthening at +15 kt; when both supports are absent, set the forecast no higher than current intensity.",
            "thresholds": {"single_unsupported_cap_kt": 15.0, "nonpositive_divergence_s-1": 0.0},
        },
    ],
    "track": [
        {
            "id": "translation_limit",
            "check": "Translation limit",
            "trigger": "The predicted 24-hour displacement exceeds 1,800 km.",
            "revision": "Shorten displacement to 1,800 km while preserving the predicted bearing.",
            "thresholds": {"maximum_24h_translation_km": 1800.0},
        },
        {
            "id": "basin_and_equator_validity",
            "check": "Basin and equator validity",
            "trigger": "The endpoint leaves the basin or crosses the equator from beyond +/-2 degrees latitude without supporting motion.",
            "revision": "Move an out-of-domain endpoint to the nearest admissible point on the path and constrain an unsupported crossing to +/-0.5 degrees latitude.",
            "thresholds": {"crossing_origin_limit_deg": 2.0, "constrained_endpoint_lat_deg": 0.5},
        },
        {
            "id": "historical_motion_continuity",
            "check": "Historical motion continuity",
            "trigger": "Forecast displacement exceeds twice the recent 24-hour displacement, or bearing differs by more than 120 degrees without recurvature evidence.",
            "revision": "Cap displacement at twice the recent value and blend a directionally inconsistent endpoint with the 24-hour persistence endpoint.",
            "thresholds": {"maximum_speed_ratio": 2.0, "maximum_bearing_difference_deg": 120.0},
        },
        {
            "id": "steering_flow_agreement",
            "check": "Steering-flow agreement",
            "trigger": "The endpoint differs from 24-hour 500 hPa steering-flow advection by over 300 km or opposes recent motion and steering.",
            "revision": "Blend model and steering endpoints with model weight 0.20-0.75, decreasing model weight as disagreement increases.",
            "thresholds": {
                "maximum_endpoint_disagreement_km": 300.0,
                "minimum_model_weight": 0.20,
                "maximum_model_weight": 0.75,
            },
        },
    ],
}


def rules_for_stage(stage: str) -> list[dict[str, Any]]:
    """Return a defensive copy of the rules for one workflow stage."""

    if stage not in PHYSICAL_RULES:
        raise ValueError(f"Unknown physical-audit stage: {stage}")
    return deepcopy(PHYSICAL_RULES[stage])

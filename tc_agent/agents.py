"""Workflow nodes for data preparation, prediction, auditing, and aggregation."""

from __future__ import annotations

import json
import os
import re
from typing import Any

from .data_agent import DataAgent, build_intensity_case_package, build_llm_case_package
from .llm_client import LLMClient
from .physics import check_detection, check_intensity, check_track
from .physics_llm import run_physics_llm_check
from .prompts import DETECTION_PROMPT, INTENSITY_PROMPT, TRACK_PROMPT
from .time_utils import to_time_key


def append_trace(
    state: dict[str, Any],
    *,
    stage: str,
    basin: str | None,
    summary: str,
    reasoning: str | None = None,
    supporting_data: list[Any] | None = None,
    physics_basis: dict[str, Any] | None = None,
    issues: list[dict[str, Any]] | None = None,
    revisions: list[str] | None = None,
) -> list[dict[str, Any]]:
    trace = list(state.get("evidence_trace", []))
    trace.append(
        {
            "stage": stage,
            "basin": basin,
            "summary": summary,
            "reasoning": reasoning or "",
            "supporting_data": supporting_data or [],
            "physics_basis": physics_basis or {},
            "issues": issues or [],
            "revisions": revisions or [],
        }
    )
    return trace


def data_physics_basis(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "time_key": case.get("time_key"),
        "history_cases": len(case.get("history", [])),
        "raw_paths": {
            "image": case.get("paths", {}).get("image"),
            "gph": case.get("paths", {}).get("gph"),
            "sst": case.get("paths", {}).get("sst"),
        },
    }


def storm_reasoning(result: dict[str, Any]) -> str:
    reasoning = result.get("reasoning", "")
    if isinstance(reasoning, str):
        return reasoning
    return json.dumps(reasoning, ensure_ascii=False) if reasoning else ""


def compact_text(value: Any, max_chars: int = 900) -> Any:
    if isinstance(value, str):
        text = value.strip()
        return text if len(text) <= max_chars else text[: max_chars - 3].rstrip() + "..."
    if isinstance(value, dict):
        return {k: compact_text(v, max_chars=max_chars) for k, v in value.items()}
    if isinstance(value, list):
        return [compact_text(v, max_chars=max_chars) for v in value[:8]]
    return value


def state_without_reasoning(result: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(result, dict):
        return {}
    return {k: v for k, v in result.items() if k != "reasoning"}


def compact_audit(check: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(check, dict):
        return {}
    basis = check.get("physics_basis", {}) if isinstance(check.get("physics_basis"), dict) else {}
    return {
        "passed": check.get("passed"),
        "decision_tier": basis.get("decision_tier"),
        "revision_type": basis.get("revision_type"),
        "issues": [
            {
                "type": issue.get("type"),
                "severity": issue.get("severity"),
                "description": compact_text(issue.get("description", ""), max_chars=220),
            }
            for issue in check.get("issues", [])[:5]
            if isinstance(issue, dict)
        ],
        "revisions": [compact_text(x, max_chars=220) for x in check.get("revisions", [])[:5]],
    }


def shared_state_mode():
    mode = os.getenv("TC_SHARED_STATE_MODE", "full")
    if mode not in {"full", "no_reasoning", "none"}:
        raise ValueError(f"Unknown shared state mode: {mode}")
    return mode


def downstream_payload(payload, ids):
    """Ablate task prompts after crop construction. Auditors retain their inputs."""
    mode = shared_state_mode()
    if mode == "full":
        return payload
    if mode == "no_reasoning":
        for entry in payload["upstream_context"].values():
            entry.pop("reasoning_summary", None)
        if "intensity" in payload:
            payload["intensity"] = state_without_reasoning(payload["intensity"])
        return payload

    def strip(value):
        if isinstance(value, dict):
            return {k: strip(v) for k, v in value.items()
                    if k not in {"upstream_context", "detections", "intensity",
                                 "crop_geometry", "crop_window"}}
        if isinstance(value, list):
            return [strip(x) for x in value]
        return value

    return {**strip(payload), "storm_ids": ids}


def build_upstream_context(*stages: tuple[str, dict[str, Any], dict[str, Any] | None]) -> dict[str, Any]:
    """Provide downstream tools with compact, audited context without passing the full workflow trace."""

    context: dict[str, Any] = {}
    for stage, result, check in stages:
        if not isinstance(result, dict):
            continue
        context[stage] = {
            "audited_state": state_without_reasoning(result),
            "reasoning_summary": compact_text(result.get("reasoning", ""), max_chars=1200),
            "physics_audit": compact_audit(check),
        }
    return context


def data_node(state: dict[str, Any]) -> dict[str, Any]:
    logs = state.get("logs", [])
    agent = DataAgent()
    time_key = to_time_key(state["input_time"])
    basins = state.get("basins")
    data = agent.get_all_basins(time_key, basins=basins, nearest=False)
    trace = list(state.get("evidence_trace", []))
    for basin, case in data.items():
        if case.get("available"):
            trace = append_trace(
                {"evidence_trace": trace},
                stage="data_agent",
                basin=basin,
                summary="Loaded local raw image, GPH, SST arrays and 24h history window.",
                supporting_data=[raw_path_evidence(case)],
                physics_basis=data_physics_basis(case),
            )
        else:
            trace = append_trace(
                {"evidence_trace": trace},
                stage="data_agent",
                basin=basin,
                summary="No local case was found; fallback state recorded.",
                supporting_data=[case.get("fallback", {})],
            )
    logs.append(f"Data Agent loaded {sum(1 for v in data.values() if v.get('available'))} basin cases for {time_key}.")
    return {"requested_time_key": time_key, "data": data, "logs": logs, "evidence_trace": trace}


def detection_node(state: dict[str, Any]) -> dict[str, Any]:
    client = LLMClient("detection", mode=state.get("mode"))
    detections = {}
    logs = state.get("logs", [])
    trace = list(state.get("evidence_trace", []))
    for basin, case in state["data"].items():
        if not case.get("available"):
            detections[basin] = {"basin": basin, "tc_count": 0, "detections": [], "error": "data unavailable"}
            continue
        # The detection LLM receives the current basin-scale observation only.
        payload = build_llm_case_package(case, include_label=False, include_history=False)
        result = client.chat_json(DETECTION_PROMPT, payload)
        result = normalize_agent_result("detection", basin, result)
        result = ensure_detection_storm_ids(result, basin, case.get("time_key"))
        detections[basin] = result
        trace = append_trace(
            {"evidence_trace": trace},
            stage="detection_agent",
            basin=basin,
            summary=f"Detected {result.get('tc_count', 0)} candidate tropical cyclone centers.",
            reasoning=storm_reasoning(result),
            physics_basis={
                "center_count": len(result.get("detections", [])),
                "confidence": [x.get("confidence") for x in result.get("detections", [])],
            },
        )
    logs.append("Detection Agent completed basin-wise TC count and center estimates.")
    return {"detections": detections, "logs": logs, "evidence_trace": trace}


def detection_physics_node(state: dict[str, Any]) -> dict[str, Any]:
    checks = {}
    corrected = {}
    logs = state.get("logs", [])
    trace = list(state.get("evidence_trace", []))
    audit = audit_mode()
    for basin, result in state["detections"].items():
        rule_check = {} if audit in {"none", "llm"} else check_detection(basin, result, state["data"].get(basin, {}))
        if audit in {"llm", "llm_rules", "full"}:
            check = run_physics_llm_check(
                audit=audit,
                stage="detection",
                basin=basin,
                case=state["data"].get(basin, {}),
                model_output=result,
                rule_check=rule_check,
                mode=state.get("mode"),
            )
            check = confidence_only(check)
            supplemental = check.get("supplemental_evidence", {})
        else:
            supplemental = {}
            check = rule_check if audit == "rules" else {"corrected_output": result, "passed": True}
        check["audit_mode"] = audit
        check["corrected_output"] = normalize_agent_result("detection", basin, check["corrected_output"])
        check["corrected_output"] = ensure_detection_storm_ids(check["corrected_output"], basin, state["data"].get(basin, {}).get("time_key"))
        checks[basin] = check
        corrected[basin] = check["corrected_output"]
        trace = append_trace(
            {"evidence_trace": trace},
            stage="detection_physics_agent",
            basin=basin,
            summary="Audited center range, basin bounds, duplicate detections, and supplemental circulation data when needed.",
            supporting_data=[check.get("physics_basis", {}), supplemental],
            issues=check.get("issues", []),
            revisions=check.get("revisions", []),
        )
    logs.append("Physics Agent checked detection and center localization outputs.")
    return {"detections": corrected, "detection_checks": checks, "logs": logs, "evidence_trace": trace}


def intensity_node(state: dict[str, Any]) -> dict[str, Any]:
    client = LLMClient("intensity", mode=state.get("mode"))
    intensities = {}
    logs = state.get("logs", [])
    trace = list(state.get("evidence_trace", []))
    for basin, case in state["data"].items():
        if not case.get("available"):
            intensities[basin] = {"basin": basin, "storms": []}
            continue
        detection = state["detections"].get(basin, {"detections": []})
        storm_results = []
        per_storm_reasoning = []
        detections = detection.get("detections", [])
        for idx, det in enumerate(detections):
            single_detection = {
                "basin": basin,
                "tc_count": 1,
                "detections": [det],
            }
            payload = build_intensity_case_package(case, single_detection, include_label=False, gph_levels_hpa=[500])
            payload["detections"] = single_detection
            payload["upstream_context"] = build_upstream_context(
                ("detection", {**single_detection, "reasoning": detection.get("reasoning", "")},
                 state.get("detection_checks", {}).get(basin))
            )
            single_result = client.chat_json(INTENSITY_PROMPT, downstream_payload(payload, [det["storm_id"]]))
            single_result = normalize_agent_result("intensity", basin, single_result)
            single_result = align_storm_ids(single_result, [det])
            storm_results.extend(single_result.get("storms", []))
            per_storm_reasoning.append(
                {
                    "storm_id": det.get("storm_id") or f"{basin}-{idx + 1:03d}",
                    "reasoning": single_result.get("reasoning", ""),
                }
            )
        result = {
            "basin": basin,
            "storms": storm_results,
            "reasoning": {"per_storm": per_storm_reasoning},
        }
        intensities[basin] = result
        trace = append_trace(
            {"evidence_trace": trace},
            stage="intensity_agent",
            basin=basin,
            summary=f"Estimated current intensity and forecasted 24h intensity with one LLM call per detected storm ({len(detections)} call(s)).",
            reasoning=storm_reasoning(result),
            physics_basis={
                "raw_sst_path": case.get("paths", {}).get("sst"),
                "current_vmax_kt": [x.get("current_intensity", {}).get("vmax_kt") for x in result.get("storms", [])],
                "forecast_24h_vmax_kt": [x.get("forecast_24h_intensity", {}).get("vmax_kt") for x in result.get("storms", [])],
            },
        )
    logs.append("Intensity Agent completed storm-wise current and 24h intensity estimates.")
    return {"intensities": intensities, "logs": logs, "evidence_trace": trace}


def intensity_physics_node(state: dict[str, Any]) -> dict[str, Any]:
    checks = {}
    corrected = {}
    logs = state.get("logs", [])
    trace = list(state.get("evidence_trace", []))
    audit = audit_mode()
    for basin, result in state["intensities"].items():
        rule_check = {} if audit in {"none", "llm"} else check_intensity(basin, state["data"].get(basin, {}), result)
        if audit in {"llm", "llm_rules", "full"}:
            check = run_physics_llm_check(
                audit=audit,
                stage="intensity",
                basin=basin,
                case=state["data"].get(basin, {}),
                model_output=result,
                rule_check=rule_check,
                upstream_context=build_upstream_context(
                    (
                        "detection",
                        state.get("detections", {}).get(basin, {}),
                        state.get("detection_checks", {}).get(basin),
                    )
                ),
                mode=state.get("mode"),
            )
            check = confidence_only(check)
            supplemental = check.get("supplemental_evidence", {})
        else:
            supplemental = {}
            check = rule_check if audit == "rules" else {"corrected_output": result, "passed": True}
        check["audit_mode"] = audit
        check["corrected_output"] = normalize_agent_result("intensity", basin, check["corrected_output"])
        check["corrected_output"] = align_storm_ids(check["corrected_output"], state["detections"].get(basin, {}).get("detections", []))
        checks[basin] = check
        corrected[basin] = check["corrected_output"]
        trace = append_trace(
            {"evidence_trace": trace},
            stage="intensity_physics_agent",
            basin=basin,
            summary="Audited wind-pressure consistency, SST support, intensity-change limits, and shear/vorticity diagnostics when needed.",
            supporting_data=[check.get("physics_basis", {}), supplemental],
            issues=check.get("issues", []),
            revisions=check.get("revisions", []),
        )
    logs.append("Physics Agent checked intensity estimates and forecasts.")
    return {"intensities": corrected, "intensity_checks": checks, "logs": logs, "evidence_trace": trace}


def track_node(state: dict[str, Any]) -> dict[str, Any]:
    client = LLMClient("track", mode=state.get("mode"))
    tracks = {}
    logs = state.get("logs", [])
    trace = list(state.get("evidence_trace", []))
    for basin, case in state["data"].items():
        if not case.get("available"):
            tracks[basin] = {"basin": basin, "storms": []}
            continue
        intensity = state["intensities"].get(basin, {"storms": []})
        payload = build_llm_case_package(case, include_label=False, gph_levels_hpa=[500])
        payload["intensity"] = intensity
        payload["upstream_context"] = build_upstream_context(
            ("detection", state.get("detections", {}).get(basin, {}), state.get("detection_checks", {}).get(basin)),
            ("intensity", intensity, state.get("intensity_checks", {}).get(basin)),
        )
        result = client.chat_json(TRACK_PROMPT, downstream_payload(payload, [x["storm_id"] for x in intensity["storms"]]))
        result = normalize_agent_result("track", basin, result)
        result = align_storm_ids(result, intensity.get("storms", []))
        tracks[basin] = result
        trace = append_trace(
            {"evidence_trace": trace},
            stage="track_agent",
            basin=basin,
            summary="Forecasted 24h center location using history and steering context.",
            reasoning=storm_reasoning(result),
            physics_basis={
                "history_cases": len(case.get("history", [])),
                "forecast_motion_speed_kt": [x.get("motion", {}).get("speed_kt") for x in result.get("storms", [])],
                "forecast_motion_direction_deg": [x.get("motion", {}).get("direction_deg") for x in result.get("storms", [])],
            },
        )
    logs.append("Track Agent completed 24h center forecasts.")
    return {"tracks": tracks, "logs": logs, "evidence_trace": trace}


def track_physics_node(state: dict[str, Any]) -> dict[str, Any]:
    checks = {}
    corrected = {}
    logs = state.get("logs", [])
    trace = list(state.get("evidence_trace", []))
    audit = audit_mode()
    for basin, result in state["tracks"].items():
        rule_check = {} if audit in {"none", "llm"} else check_track(basin, result, state["data"].get(basin, {}))
        if audit in {"llm", "llm_rules", "full"}:
            check = run_physics_llm_check(
                audit=audit,
                stage="track",
                basin=basin,
                case=state["data"].get(basin, {}),
                model_output=result,
                rule_check=rule_check,
                upstream_context=build_upstream_context(
                    (
                        "detection",
                        state.get("detections", {}).get(basin, {}),
                        state.get("detection_checks", {}).get(basin),
                    ),
                    (
                        "intensity",
                        state.get("intensities", {}).get(basin, {}),
                        state.get("intensity_checks", {}).get(basin),
                    ),
                ),
                mode=state.get("mode"),
            )
            check = confidence_only(check)
            supplemental = check.get("supplemental_evidence", {})
        else:
            supplemental = {}
            check = rule_check if audit == "rules" else {"corrected_output": result, "passed": True}
        check["audit_mode"] = audit
        check["corrected_output"] = normalize_agent_result("track", basin, check["corrected_output"])
        check["corrected_output"] = align_storm_ids(check["corrected_output"], state["intensities"].get(basin, {}).get("storms", []))
        checks[basin] = check
        corrected[basin] = check["corrected_output"]
        trace = append_trace(
            {"evidence_trace": trace},
            stage="track_physics_agent",
            basin=basin,
            summary="Audited translation distance, equator crossing, basin plausibility, and ERA5 steering context when needed.",
            supporting_data=[check.get("physics_basis", {}), supplemental],
            issues=check.get("issues", []),
            revisions=check.get("revisions", []),
        )
    logs.append("Physics Agent checked track forecasts.")
    return {"tracks": corrected, "track_checks": checks, "logs": logs, "evidence_trace": trace}


def audit_mode() -> str:
    mode = os.getenv("TC_AUDIT_MODE")
    if mode is None:
        enabled = os.getenv("TC_PHYSICS_LLM_ENABLED", "1").lower()
        return "full" if enabled in {"1", "true", "yes", "on"} else "rules"
    if mode not in {"none", "rules", "llm", "llm_rules", "full"}:
        raise ValueError(f"Unknown TC_AUDIT_MODE: {mode}")
    return mode


def make_storm_id(basin: str, time_key: str | None, idx: int) -> str:
    return f"{basin}-{idx + 1:03d}"


def confidence_only(obj):
    if isinstance(obj, dict):
        return {k: confidence_only(v) for k, v in obj.items() if not k.startswith("uncertainty_")}
    if isinstance(obj, list):
        return [confidence_only(v) for v in obj]
    return obj


def normalize_agent_result(stage: str, basin: str, result: Any) -> dict[str, Any]:
    result = confidence_only(result)
    if isinstance(result, dict):
        reasoning: Any = None
        if isinstance(result.get("results"), dict):
            reasoning = result.get("reasoning")
            result = dict(result["results"])
        if stage == "detection":
            if is_detection_item(result):
                detection = {k: v for k, v in result.items() if k not in {"basin", "detections", "tc_count"}}
                normalized = {"basin": basin, "tc_count": 1, "detections": [detection]}
                if reasoning is not None:
                    normalized["reasoning"] = reasoning
                return remove_evidence_fields(normalized)
            result.setdefault("basin", basin)
            result.setdefault("detections", [])
            result["tc_count"] = int(result.get("tc_count", len(result.get("detections", []))))
        else:
            if is_storm_item(result):
                storm = {k: v for k, v in result.items() if k not in {"basin", "storms"}}
                normalized = {"basin": basin, "storms": [storm]}
                if reasoning is not None:
                    normalized["reasoning"] = reasoning
                return remove_evidence_fields(normalized)
            result.setdefault("basin", basin)
            result.setdefault("storms", [])
        if reasoning is not None:
            result["reasoning"] = reasoning
        return remove_evidence_fields(result)
    if isinstance(result, list):
        if stage == "detection":
            return {"basin": basin, "tc_count": len(result), "detections": result}
        return {"basin": basin, "storms": result}
    if stage == "detection":
        return {"basin": basin, "tc_count": 0, "detections": [], "schema_warning": f"Unexpected {stage} output type: {type(result).__name__}"}
    return {"basin": basin, "storms": [], "schema_warning": f"Unexpected {stage} output type: {type(result).__name__}"}


def is_detection_item(result: dict[str, Any]) -> bool:
    return any(key in result for key in ("center_lat", "center_lon", "storm_id")) and not result.get("detections")


def is_storm_item(result: dict[str, Any]) -> bool:
    storm_keys = ("current_intensity", "forecast_24h_intensity", "forecast_24h_center", "motion", "current_center")
    return any(key in result for key in storm_keys) and not result.get("storms")


def remove_evidence_fields(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: remove_evidence_fields(v) for k, v in value.items() if k != "evidence"}
    if isinstance(value, list):
        return [remove_evidence_fields(item) for item in value]
    return value


def ensure_detection_storm_ids(result: dict[str, Any], basin: str, time_key: str | None) -> dict[str, Any]:
    detections = result.get("detections", [])
    seen: set[str] = set()
    for det in detections:
        storm_id = str(det.get("storm_id") or "").strip().upper()
        if not re.fullmatch(rf"{re.escape(basin)}-\d{{3}}", storm_id, flags=re.IGNORECASE) or storm_id in seen:
            storm_id = next(make_storm_id(basin, time_key, i) for i in range(len(detections))
                            if make_storm_id(basin, time_key, i) not in seen)
        det["storm_id"] = storm_id
        seen.add(storm_id)
    result["tc_count"] = len(detections)
    return result


def align_storm_ids(result: dict[str, Any], source_items: list[dict[str, Any]]) -> dict[str, Any]:
    expected = [item.get("storm_id") for item in source_items]
    actual = [item.get("storm_id") for item in result.get("storms", [])]
    if (not all(isinstance(x, str) and x for x in expected + actual)
            or len(set(expected)) != len(expected) or len(actual) != len(expected)
            or set(actual) != set(expected)):
        raise ValueError("Missing, duplicate or unexpected downstream storm IDs")
    return result


def index_by_storm_id(items: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {item["storm_id"]: item for item in items if item.get("storm_id")}


def aggregate_node(state: dict[str, Any]) -> dict[str, Any]:
    basins_out = {}
    for basin, detection in state.get("detections", {}).items():
        case = state.get("data", {}).get(basin, {})
        intensity_storms = state.get("intensities", {}).get(basin, {}).get("storms", [])
        track_storms = state.get("tracks", {}).get(basin, {}).get("storms", [])
        checks = {
            "detection": state.get("detection_checks", {}).get(basin, {}),
            "intensity": state.get("intensity_checks", {}).get(basin, {}),
            "track": state.get("track_checks", {}).get(basin, {}),
        }
        storms = []
        intensity_by_id = index_by_storm_id(intensity_storms)
        track_by_id = index_by_storm_id(track_storms)
        for idx, det in enumerate(detection.get("detections", [])):
            storm_id = det.get("storm_id")
            intensity = intensity_by_id[storm_id]
            track = track_by_id[storm_id]
            cur_i = intensity.get("current_intensity", {})
            fc_i = intensity.get("forecast_24h_intensity", {})
            fc_c = track.get("forecast_24h_center", {})
            storms.append(
                {
                    "storm_id": storm_id or intensity.get("storm_id") or track.get("storm_id"),
                    "center": {"lat": det.get("center_lat"), "lon": det.get("center_lon")},
                    "intensity": cur_i,
                    "forecast_24h": {"center": fc_c, "intensity": fc_i},
                    "confidence": {
                        "detection": det.get("confidence"),
                        "intensity": cur_i.get("confidence"),
                        "track": track.get("confidence"),
                    },
                    "explanation": {
                        "detection_reasoning": detection.get("reasoning", ""),
                        "intensity_reasoning": state.get("intensities", {}).get(basin, {}).get("reasoning", ""),
                        "track_reasoning": state.get("tracks", {}).get(basin, {}).get("reasoning", ""),
                    },
                    "physics_consistency": {
                        "detection": checks["detection"],
                        "intensity": checks["intensity"],
                        "track": checks["track"],
                    },
                    "interpretability": build_storm_interpretability(
                        basin=basin,
                        case=case,
                        detection=det,
                        intensity=intensity,
                        track=track,
                        stage_reasoning={
                            "detection": detection.get("reasoning", ""),
                            "intensity": state.get("intensities", {}).get(basin, {}).get("reasoning", ""),
                            "track": state.get("tracks", {}).get(basin, {}).get("reasoning", ""),
                        },
                        checks=checks,
                    ),
                }
            )
        basins_out[basin] = {
            "tc_count": len(storms),
            "storms": storms,
            "data_time_key": case.get("time_key"),
            "interpretability": build_basin_interpretability(basin=basin, case=case, detection=detection, checks=checks),
        }
    output = {
        "time": state.get("requested_time_key"),
        "audit_mode": audit_mode(),
        "shared_state_mode": shared_state_mode(),
        "basins": basins_out,
        "interpretability": build_global_interpretability(state, basins_out),
        "reasoning_trace": state.get("evidence_trace", []),
        "logs": state.get("logs", []),
    }
    return {"final_output": output}


def build_storm_interpretability(
    *,
    basin: str,
    case: dict[str, Any],
    detection: dict[str, Any],
    intensity: dict[str, Any],
    track: dict[str, Any],
    stage_reasoning: dict[str, str],
    checks: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    cur_i = intensity.get("current_intensity", {})
    fc_i = intensity.get("forecast_24h_intensity", {})
    fc_c = track.get("forecast_24h_center", {})
    center = {"lat": detection.get("center_lat"), "lon": detection.get("center_lon")}
    return {
        "headline": summarize_storm(center=center, cur_i=cur_i, fc_c=fc_c, fc_i=fc_i),
        "decision_path": [
            step_summary("detection", checks.get("detection", {})),
            step_summary("intensity", checks.get("intensity", {})),
            step_summary("track", checks.get("track", {})),
        ],
        "reasoning": {
            "detection": stage_reasoning.get("detection", ""),
            "intensity": stage_reasoning.get("intensity", ""),
            "track": stage_reasoning.get("track", ""),
        },
        "key_data_sources": {
            "satellite": evidence_item("satellite", case.get("paths", {}).get("image"), "Raw satellite image array used for cloud organization and cold cloud-top context."),
            "sst": evidence_item("sst", case.get("paths", {}).get("sst"), "Raw SST array used for ocean thermal support."),
            "geopotential": evidence_item("geopotential", case.get("paths", {}).get("gph"), "Raw GPH array used for pressure and steering context."),
            "history": {"source": "data.history", "value": len(case.get("history", [])), "claim": "Number of previous cases available for temporal reasoning."},
        },
        "confidence_rationale": {
            "detection": confidence_entry(detection.get("confidence")),
            "intensity": confidence_entry(cur_i.get("confidence")),
            "track": confidence_entry(track.get("confidence")),
        },
        "physics_audit": summarize_checks(checks),
        "data_limitations": collect_data_limitations(case, checks),
        "provenance": {
            "basin": basin,
            "time_key": case.get("time_key"),
            "paths": case.get("paths", {}),
            "fallback": case.get("fallback", {}),
        },
    }


def build_basin_interpretability(*, basin: str, case: dict[str, Any], detection: dict[str, Any], checks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    tc_count = detection.get("tc_count", 0)
    summary = f"{basin}: {tc_count} tropical cyclone candidate(s) after detection and physics audit."
    if not case.get("available"):
        summary = f"{basin}: data unavailable; no physically auditable TC output was produced."
    return {
        "summary": summary,
        "data_evidence": {
            "satellite": evidence_item("satellite", case.get("paths", {}).get("image"), "Raw satellite image array used for basin-scale convective organization."),
            "sst": evidence_item("sst", case.get("paths", {}).get("sst"), "Raw SST array used for basin-scale SST support."),
            "geopotential": evidence_item("geopotential", case.get("paths", {}).get("gph"), "Raw GPH array used for pressure and steering context."),
        },
        "physics_audit": summarize_checks(checks),
        "data_limitations": collect_data_limitations(case, checks),
    }


def build_global_interpretability(state: dict[str, Any], basins_out: dict[str, Any]) -> dict[str, Any]:
    counts = {basin: info.get("tc_count", 0) for basin, info in basins_out.items()}
    return {
        "summary": f"Workflow completed for {len(basins_out)} basin(s) at {state.get('requested_time_key')}.",
        "basin_tc_counts": counts,
        "stages": [
            "data_agent",
            "detection_agent",
            "detection_physics_agent",
            "intensity_agent",
            "intensity_physics_agent",
            "track_agent",
            "track_physics_agent",
            "aggregator",
        ],
        "audit_note": "Storm-level interpretability summarizes structured agent reasoning, confidence, physical checks, revisions, supplemental data, and provenance.",
    }


def summarize_storm(*, center: dict[str, Any], cur_i: dict[str, Any], fc_c: dict[str, Any], fc_i: dict[str, Any]) -> str:
    return (
        f"Candidate center=({center.get('lat')}, {center.get('lon')}), "
        f"current vmax={cur_i.get('vmax_kt')} kt, "
        f"24h center=({fc_c.get('lat')}, {fc_c.get('lon')}), "
        f"24h vmax={fc_i.get('vmax_kt')} kt."
    )


def step_summary(stage: str, check: dict[str, Any]) -> dict[str, Any]:
    basis = check.get("physics_basis", {})
    return {
        "stage": stage,
        "passed": check.get("passed"),
        "revision_type": basis.get("revision_type"),
        "decision_tier": basis.get("decision_tier"),
        "rules_checked": basis.get("rules_checked") or basis.get("rules") or [],
        "reasoning": basis.get("reasoning"),
        "issues": check.get("issues", []),
        "revisions": check.get("revisions", []),
        "before_after": basis.get("before_after"),
    }


def summarize_checks(checks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {stage: step_summary(stage, check or {}) for stage, check in checks.items()}


def evidence_item(source: str, text: str | None, claim: str) -> dict[str, Any]:
    value = text or ""
    key = "path" if value.endswith((".npy", ".npz", ".nc")) else "excerpt"
    return {"source": source, "claim": claim, key: value[:500]}


def raw_path_evidence(case: dict[str, Any]) -> dict[str, Any]:
    return {
        "source": "raw_paths",
        "image": case.get("paths", {}).get("image"),
        "gph": case.get("paths", {}).get("gph"),
        "sst": case.get("paths", {}).get("sst"),
        "history_cases": len(case.get("history", [])),
    }


def normalize_evidence(items: list[Any]) -> list[dict[str, Any]]:
    out = []
    for item in items:
        if isinstance(item, dict):
            out.append(item)
        else:
            out.append({"source": "agent_output", "claim": str(item)[:700]})
    return out


def confidence_entry(value: Any) -> dict[str, Any]:
    try:
        confidence = float(value)
    except Exception:
        confidence = None
    if confidence is None:
        level = "unknown"
        routing = "requires_review"
    elif confidence < 0.3:
        level = "very_low"
        routing = "review_only"
    elif confidence < 0.6:
        level = "low"
        routing = "retain_with_review"
    elif confidence < 0.75:
        level = "medium"
        routing = "usable_with_caution"
    else:
        level = "high"
        routing = "normal_use"
    return {
        "value": value,
        "level": level,
        "requires_review": routing in {"review_only", "retain_with_review"},
        "routing": routing,
        "rationale": "Confidence determines which predictions need review and which should be treated with caution.",
    }


def collect_data_limitations(case: dict[str, Any], checks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    limitations = []
    if not case.get("available"):
        limitations.append({"type": "data_unavailable", "description": str(case.get("fallback", {}))})
    for stage, check in checks.items():
        supplemental = check.get("supplemental_evidence", {}) if check else {}
        download = supplemental.get("download", {})
        if supplemental.get("required") and not download.get("paths"):
            limitations.append(
                {
                    "type": "supplemental_unavailable",
                    "stage": stage,
                    "description": "; ".join(download.get("messages", [])) or str(download),
                }
            )
    return limitations

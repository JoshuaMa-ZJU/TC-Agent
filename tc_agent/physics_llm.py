"""LLM-guided physical audit with deterministic checks and optional evidence."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Callable

from .data_agent import build_intensity_case_package, build_llm_case_package
from .llm_client import LLMClient
from .physical_rules import rules_for_stage
from .physics import apply_confidence_policy, is_blocking_issue
from .prompts import PHYSICS_FINAL_PROMPT, PHYSICS_REVIEW_PROMPT
from .supplemental import SupplementalEvidenceAgent, revise_track_with_steering


RuleCheckFn = Callable[..., dict[str, Any]]


def run_physics_llm_check(
    *,
    audit: str = "full",
    stage: str,
    basin: str,
    case: dict[str, Any],
    model_output: dict[str, Any],
    rule_check: dict[str, Any],
    upstream_context: dict[str, Any] | None = None,
    mode: str | None,
) -> dict[str, Any]:
    client = LLMClient("physics", mode=mode)
    payload = build_physics_payload(
        stage,
        basin,
        case,
        model_output,
        rule_check,
        upstream_context=upstream_context,
    )
    if audit in {"llm", "llm_rules"}:
        payload.pop("available_tools")
        if audit == "llm":
            for key in ("physical_rules", "deterministic_rule_check", "dataset_evidence_guidance"):
                payload.pop(key)
            payload["output_contract"]["physics_basis"] = "Evidence supporting the decision"
        prompt = (
            "Review the prediction and rationale using the supplied inputs. "
            "Retain supported predictions and correct unsupported ones. "
            "Return a JSON object following output_contract, preserving storm IDs. "
            "No external data are available."
        )
        if audit == "llm_rules":
            prompt += " Apply the supplied physical rules and deterministic checks."
        raw = client.chat_json(prompt, payload)
        if not isinstance(raw.get("corrected_output"), dict):
            raise ValueError("Audit response lacks corrected_output")
        if audit == "llm":
            return raw
        return normalize_check(stage, raw, model_output)

    try:
        review = client.chat_json(PHYSICS_REVIEW_PROMPT, payload)
    except Exception as exc:
        return with_fallback_error(rule_check, "physics_llm_initial_failed", exc)

    supplemental = {"required": False, "reason": "Physics LLM did not request supplemental data.", "diagnostics": {}}
    request = review.get("supplemental_request") or {}
    needs_supplemental = bool(review.get("needs_supplemental") or request.get("required"))
    if not needs_supplemental and review_indicates_clean_pass(review):
        check = normalize_check(stage, clean_pass_check(stage, review, model_output), model_output)
        check = preserve_detection_candidates_when_uncertain(stage, check, model_output)
        check["supplemental_evidence"] = supplemental
        check["llm_review"] = {
            "initial": review,
            "model": client.model,
            "fallback_rule_check_available": True,
            "final_pass_skipped": True,
            "final_pass_skip_reason": "Initial physics review passed with no issues, revisions, or supplemental request.",
        }
        return check

    if needs_supplemental:
        try:
            supplemental = SupplementalEvidenceAgent().fetch_requested(
                stage=stage,
                basin=basin,
                case=case,
                model_output=model_output,
                request=request,
            )
        except Exception as exc:
            supplemental = {
                "required": True,
                "reason": request.get("reason") or "Physics LLM requested supplemental evidence.",
                "download": {"attempted": True, "downloaded": False, "error": str(exc)},
                "diagnostics": {},
            }

    final_payload = {
        **payload,
        "initial_physics_llm_review": review,
        "supplemental_evidence": supplemental,
    }
    if stage == "track":
        pressure = supplemental.get("diagnostics", {}).get("era5_pressure", {})
        if any("steering_500" in row for row in pressure.get("by_storm", {}).values()):
            proposal = revise_track_with_steering(deepcopy(rule_check), pressure)
            final_payload["steering_proposal"] = proposal["corrected_output"]
    attach_supplemental_visual_evidence(final_payload, supplemental, case)
    try:
        final = client.chat_json(PHYSICS_FINAL_PROMPT, final_payload)
    except Exception as exc:
        fallback = normalize_check(stage, review.get("check") or rule_check, model_output)
        return with_fallback_error(fallback, "physics_llm_final_failed", exc, supplemental=supplemental, review=review)

    check = normalize_check(stage, final, model_output)
    check = preserve_detection_candidates_when_uncertain(stage, check, model_output)
    check["supplemental_evidence"] = supplemental
    check["llm_review"] = {
        "initial": review,
        "model": client.model,
        "fallback_rule_check_available": True,
    }
    return check


def review_indicates_clean_pass(review: dict[str, Any]) -> bool:
    check = review.get("check") if isinstance(review.get("check"), dict) else {}
    passed = check.get("passed", review.get("passed"))
    if passed is not True:
        return False
    issues = normalize_issues(check.get("issues", review.get("issues") or []))
    if issues:
        return False
    revisions = check.get("revisions", review.get("revisions") or [])
    if revisions:
        return False
    return True


def clean_pass_check(stage: str, review: dict[str, Any], model_output: dict[str, Any]) -> dict[str, Any]:
    check = review.get("check") if isinstance(review.get("check"), dict) else {}
    basis = check.get("physics_basis") if isinstance(check.get("physics_basis"), dict) else {}
    if not basis:
        basis = review.get("physics_basis") if isinstance(review.get("physics_basis"), dict) else {}
    if not basis:
        basis = {
            "initial_review": review.get("reasoning")
            or review.get("assessment")
            or "Initial physics review accepted the upstream output without requesting supplemental evidence.",
        }
    return {
        "task": check.get("task") or stage,
        "passed": True,
        "physics_basis": basis,
        "issues": [],
        "revisions": [],
        "corrected_output": deepcopy(model_output),
    }


def review_check_is_finalizable(review: dict[str, Any]) -> bool:
    check = review.get("check")
    if not isinstance(check, dict):
        return False
    corrected = check.get("corrected_output")
    if not isinstance(corrected, dict):
        return False
    if not isinstance(check.get("physics_basis"), dict):
        return False
    if not isinstance(check.get("issues"), list):
        return False
    if not isinstance(check.get("revisions"), list):
        return False
    if "passed" not in check:
        return False
    if any(is_blocking_issue(issue) for issue in normalize_issues(check.get("issues"))):
        return False
    return True


def build_physics_payload(
    stage: str,
    basin: str,
    case: dict[str, Any],
    model_output: dict[str, Any],
    rule_check: dict[str, Any],
    *,
    upstream_context: dict[str, Any] | None = None,
) -> dict[str, Any]:
    package = build_stage_case_package(stage, case, model_output)
    image_inputs = package.pop("_image_inputs", [])
    return {
        "stage": stage,
        "basin": basin,
        "source_data": package,
        "physical_rules": rules_for_stage(stage),
        "deterministic_rule_check": rule_check,
        "audited_upstream_context": upstream_context or {},
        "dataset_evidence_guidance": dataset_evidence_guidance(case, stage=stage),
        "model_output": model_output,
        "available_tools": available_tools_schema(),
        "_image_inputs": image_inputs,
        "output_contract": {
            "task": stage,
            "passed": "boolean; true only when output is physically acceptable after any correction",
            "physics_basis": "dict with rule-by-rule reasoning, upstream-reasoning audit, and key values",
            "issues": "list of {type, severity, description}",
            "revisions": "list of concise revision descriptions",
            "corrected_output": "same schema as model_output, including structured reasoning when present, corrected conservatively",
        },
    }


def build_stage_case_package(
    stage: str,
    case: dict[str, Any],
    model_output: dict[str, Any],
) -> dict[str, Any]:
    """Reconstruct the exact stage-visible multimodal input for the auditor."""

    if not case.get("available"):
        return {"available": False}
    if stage == "detection":
        return build_llm_case_package(case, include_label=False, include_history=False)
    if stage == "track":
        return build_llm_case_package(
            case,
            include_label=False,
            gph_levels_hpa=[500],
            include_history=True,
        )
    if stage == "intensity":
        detections = []
        for storm in model_output.get("storms", []):
            center = storm.get("center") or storm.get("current_center") or {}
            if center.get("lat") is None or center.get("lon") is None:
                continue
            detections.append(
                {
                    "storm_id": storm.get("storm_id"),
                    "center_lat": center["lat"],
                    "center_lon": center["lon"],
                }
            )
        return build_intensity_case_package(
            case,
            {"basin": case.get("basin"), "tc_count": len(detections), "detections": detections},
            include_label=False,
            crop_radius_deg=10.0,
            gph_levels_hpa=[500],
        )
    raise ValueError(f"Unknown physical-audit stage: {stage}")


def attach_supplemental_visual_evidence(
    payload: dict[str, Any],
    supplemental: dict[str, Any],
    case: dict[str, Any],
) -> None:
    paths = supplemental_case_paths(supplemental.get("processed_paths") or {})
    if not paths:
        return
    gph_levels_hpa = [500] if payload.get("stage") in {"intensity", "track"} else None
    package = build_llm_case_package(
        {
            "available": True,
            "time_key": case.get("time_key"),
            "basin": case.get("basin"),
            "paths": paths,
            "history": [],
        },
        include_label=False,
        gph_levels_hpa=gph_levels_hpa,
    )
    supplemental_images = package.pop("_image_inputs", [])
    if not supplemental_images:
        return
    supplemental["visual_data"] = package.get("visual_data")
    supplemental.setdefault("diagnostics", {})["visual_evidence"] = {
        "image_count": len(supplemental_images),
        "modalities": [item.get("modality") for item in supplemental_images],
        "image_assets": package.get("visual_data", {}).get("image_assets", []),
        "gph_image_assets": package.get("visual_data", {}).get("gph", {}).get("image_assets", []),
    }
    payload.setdefault("_image_inputs", []).extend(supplemental_images)


def supplemental_case_paths(processed_paths: dict[str, str]) -> dict[str, str]:
    mapping = {
        "processed_image": "image",
        "processed_gph": "gph",
        "processed_sst": "sst",
    }
    return {case_key: processed_paths[processed_key] for processed_key, case_key in mapping.items() if processed_paths.get(processed_key)}


def available_tools_schema() -> dict[str, Any]:
    return {
        "download_supplemental_era5": {
            "description": "Requests supplemental ERA5 environmental fields only. Satellite imagery is already present in source_data, so GridSat or other satellite downloads are intentionally unavailable. The Python agent downloads ERA5, processes it into basin-cropped artifacts where possible, and returns diagnostics to the final physics LLM pass.",
            "request_schema": {
                "required": "boolean",
                "reason": "string",
                "sources": "must be ['era5'] when required; no GridSat requests are allowed",
                "era5_pressure_variables": [
                    "geopotential",
                    "u_component_of_wind",
                    "v_component_of_wind",
                    "vorticity",
                    "divergence",
                    "vertical_velocity",
                ],
                "era5_single_variables": [
                    "mean_sea_level_pressure",
                    "sea_surface_temperature",
                    "10m_u_component_of_wind",
                    "10m_v_component_of_wind",
                ],
            },
        }
    }


def dataset_evidence_guidance(case: dict[str, Any], *, stage: str | None = None) -> dict[str, Any]:
    gph_interpretation = (
        "Use the attached 500 hPa GPH/environment heatmap in source_data.visual_data as broad mid-level context; do not infer exact shear or winds unless supplemental ERA5 winds are available."
        if stage in {"intensity", "track"}
        else "Use the attached GPH heatmaps in source_data.visual_data. Coherent low values or gradients near a candidate support a disturbance or steering environment."
    )
    return {
        "primary_audit_question": "Does the upstream output match the attached satellite, GPH, SST, and history images?",
        "raw_paths": {
            "image": case.get("paths", {}).get("image"),
            "gph": case.get("paths", {}).get("gph"),
            "sst": case.get("paths", {}).get("sst"),
        },
        "satellite_interpretation": "Use the attached satellite image in source_data.visual_data; it is evidence for cloud-top/convective structure, not direct proof of surface circulation.",
        "gph_interpretation": gph_interpretation,
        "sst_interpretation": "Use the attached SST heatmap rendered from Celsius arrays. Judge local warm-water support near the candidate and surrounding area; do not rely on text docs or precomputed statistics.",
        "sst_value_thresholds": {
            "strong": "nearby/broad raw SST >= 28C",
            "moderate": "nearby raw SST 26.5-28C",
            "marginal": "nearby raw SST 25-26.5C",
            "weak": "nearby raw SST < 25C",
        },
        "case_context": {
            "basin": case.get("basin"),
            "time_key": case.get("time_key"),
            "history_cases": len(case.get("history", [])),
        },
        "supplemental_policy": "Request extra ERA5 environmental data only when source evidence is contradictory, a key environmental variable would change the decision, or confidence is low for a physically important reason. Do not request GridSat because satellite imagery is already provided.",
        "correction_policy": "If source evidence broadly supports the upstream result and no major contradiction exists, pass it. Prefer confidence adjustment and explanation over deletion.",
    }


def normalize_check(stage: str, raw: dict[str, Any], original_output: dict[str, Any]) -> dict[str, Any]:
    check = deepcopy(raw)
    if "check" in check and isinstance(check["check"], dict):
        check = deepcopy(check["check"])
    check["task"] = str(check.get("task") or stage)
    check["passed"] = bool(check.get("passed", not check.get("issues")))
    check["physics_basis"] = check.get("physics_basis") if isinstance(check.get("physics_basis"), dict) else {}
    check["issues"] = normalize_issues(check.get("issues"))
    check["revisions"] = [str(x) for x in (check.get("revisions") or [])]
    corrected = check.get("corrected_output")
    check["corrected_output"] = corrected if isinstance(corrected, dict) else deepcopy(original_output)
    if original_output.get("reasoning") and not check["corrected_output"].get("reasoning"):
        check["corrected_output"]["reasoning"] = original_output["reasoning"]
    existing_revisions = list(check["revisions"])
    issue_count_before_policy = len(check["issues"])
    apply_confidence_policy(stage, original_output, check["corrected_output"], check["issues"], check["physics_basis"])
    policy_revisions = [str(x.get("description", x)) for x in check["issues"][issue_count_before_policy:] if isinstance(x, dict)]
    check["revisions"] = existing_revisions + policy_revisions
    check["passed"] = not any(is_blocking_issue(x) for x in check["issues"])
    return check


def preserve_detection_candidates_when_uncertain(stage: str, check: dict[str, Any], original_output: dict[str, Any]) -> dict[str, Any]:
    if stage != "detection":
        return check
    original_detections = original_output.get("detections", [])
    corrected = check.get("corrected_output", {})
    if not original_detections or corrected.get("detections"):
        return check
    issue_text = " ".join(str(x.get("description", "")) for x in check.get("issues", []))
    strong_rejection_terms = ["physically impossible", "duplicate", "outside physical search bounds"]
    if any(term in issue_text.lower() for term in strong_rejection_terms):
        return check

    restored = deepcopy(original_output)
    for det in restored.get("detections", []):
        det["confidence"] = min(float(det.get("confidence", 0.5)), 0.45)
    restored["tc_count"] = len(restored.get("detections", []))
    check["corrected_output"] = restored
    check.setdefault("issues", []).append(
        {
            "type": "candidate_retained_with_low_confidence",
            "severity": "medium",
            "description": "Physics guardrail restored candidate detections with reduced confidence instead of deleting them under uncertainty.",
        }
    )
    check.setdefault("revisions", []).append("Restored candidate detections with reduced confidence for downstream auditing.")
    check["passed"] = False
    return check


def normalize_issues(raw: Any) -> list[dict[str, str]]:
    issues = []
    for item in raw or []:
        if isinstance(item, dict):
            issues.append(
                {
                    "type": str(item.get("type") or "physics_issue"),
                    "severity": str(item.get("severity") or "medium"),
                    "description": str(item.get("description") or item),
                }
            )
        else:
            issues.append({"type": "physics_issue", "severity": "medium", "description": str(item)})
    return issues


def with_fallback_error(
    check: dict[str, Any],
    error_type: str,
    exc: Exception,
    *,
    supplemental: dict[str, Any] | None = None,
    review: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out = deepcopy(check)
    out.setdefault("issues", []).append({"type": error_type, "severity": "low", "description": str(exc)})
    out.setdefault("revisions", []).append("Used deterministic physics fallback because the physics LLM path failed.")
    out["passed"] = not out.get("issues")
    if supplemental is not None:
        out["supplemental_evidence"] = supplemental
    out["llm_review"] = {"error": str(exc), "initial": review or {}, "fallback_used": True}
    return out

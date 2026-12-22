"""Compute the task metrics reported for TC-Agent JSONL result files."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.optimize import linear_sum_assignment

from tc_agent.geo import haversine_km


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
                if not isinstance(record, dict):
                    raise ValueError(f"Expected an object on line {line_number} of {path}")
                records.append(record)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
    if not records:
        raise ValueError(f"No cases in {path}")
    return records


def _result(record, key):
    data = record[key]["results"] if key == "pred" else record[key]
    if not isinstance(data, dict):
        raise ValueError("Expected objects in pred.results and gt")
    return data


def _storms(data, key):
    items = data.get(key)
    if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
        raise ValueError(f"Expected a list of storm objects in {key}")
    return items


def _detections(data):
    centers = [(float(d["center_lat"]), float(d["center_lon"]))
               for d in _storms(data, "detections")]
    return centers, int(data["tc_count"])


def _wind(storm, period):
    wind = float(storm[f"{period}_intensity"]["vmax_kt"])
    if not math.isfinite(wind):
        raise ValueError(f"Non-finite wind for {period}")
    return wind


def _mae_rmse(errors: Iterable[float]) -> tuple[float, float]:
    values = np.asarray(list(errors), dtype=float)
    if values.size == 0:
        return math.nan, math.nan
    return float(np.mean(np.abs(values))), float(np.sqrt(np.mean(values**2)))


def _audit_outcomes(records: Iterable[dict[str, Any]]) -> dict[str, float | int]:
    counts: Counter[str] = Counter()
    for record in records:
        audit = record.get("physics_audit")
        audits = audit if isinstance(audit, list) else [audit] if isinstance(audit, dict) else []
        for item in audits:
            if not isinstance(item, dict):
                raise ValueError("Expected an object in physics_audit")
            outcome = str(item.get("outcome", "")).lower()
            if outcome:
                counts[outcome] += 1
    total = sum(counts.values())
    result: dict[str, float | int] = {"audit_count": total}
    for outcome in ("pass", "improved", "harmed"):
        result[f"{outcome}_count"] = counts[outcome]
        result[f"{outcome}_rate"] = counts[outcome] / total if total else math.nan
    result["net_correction_rate"] = (
        (counts["improved"] - counts["harmed"]) / total if total else math.nan
    )
    return result


def evaluate_detection(
    records: list[dict[str, Any]], threshold_km: float = 300.0
) -> dict[str, float | int]:
    """Evaluate count, detection, and localization using paper-aligned matching."""

    count_errors: list[float] = []
    localization_errors: list[float] = []
    true_positive = false_positive = false_negative = 0

    for record in records:
        predicted, pred_count = _detections(_result(record, "pred"))
        reference, true_count = _detections(_result(record, "gt"))
        count_errors.append(float(pred_count - true_count))

        if not predicted:
            false_negative += len(reference)
            continue
        if not reference:
            false_positive += len(predicted)
            continue

        distances = np.asarray(
            [
                [
                    haversine_km(*pred_storm, *true_storm)
                    for true_storm in reference
                ]
                for pred_storm in predicted
            ],
            dtype=float,
        )
        rows, columns = linear_sum_assignment(distances)
        accepted = [
            float(distances[row, column])
            for row, column in zip(rows, columns)
            if distances[row, column] <= threshold_km
        ]
        matched = len(accepted)
        localization_errors.extend(accepted)
        true_positive += matched
        false_positive += len(predicted) - matched
        false_negative += len(reference) - matched

    count_mae, count_rmse = _mae_rmse(count_errors)
    localization_mae, localization_rmse = _mae_rmse(localization_errors)
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    metrics: dict[str, float | int] = {
        "cases": len(records),
        "count_mae": count_mae,
        "count_rmse": count_rmse,
        "miss_rate": 1.0 - recall,
        "false_alarm_rate": 1.0 - precision,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "localization_mae_km": localization_mae,
        "localization_rmse_km": localization_rmse,
        "matched_centers": true_positive,
        "threshold_km": threshold_km,
    }
    metrics.update(_audit_outcomes(records))
    return metrics


def _paired_storms(record: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    predicted = _storms(_result(record, "pred"), "storms")
    reference = _storms(_result(record, "gt"), "storms")
    if not predicted and not reference:
        return []
    if not predicted or not reference:
        raise ValueError("Downstream evaluation requires paired storms")

    def by_id(items):
        index = {}
        for item in items:
            sid = item.get("storm_id")
            if sid in (None, "") or str(sid) in index:
                raise ValueError("Expected unique, nonempty storm IDs on both sides")
            index[str(sid)] = item
        return index

    pred, truth = by_id(predicted), by_id(reference)
    if pred.keys() != truth.keys():
        raise ValueError("Storm IDs differ. Align downstream cases before evaluation.")
    return [(pred[sid], truth[sid]) for sid in pred]


def evaluate_intensity(records: list[dict[str, Any]]) -> dict[str, float | int]:
    current_errors: list[float] = []
    forecast_errors: list[float] = []
    for record in records:
        for predicted, reference in _paired_storms(record):
            current_errors.append(_wind(predicted, "current") - _wind(reference, "current"))
            forecast_errors.append(_wind(predicted, "forecast_24h") - _wind(reference, "forecast_24h"))
    current_mae, current_rmse = _mae_rmse(current_errors)
    forecast_mae, forecast_rmse = _mae_rmse(forecast_errors)
    metrics: dict[str, float | int] = {
        "cases": len(records),
        "storm_instances": len(current_errors),
        "current_intensity_mae_kt": current_mae,
        "current_intensity_rmse_kt": current_rmse,
        "forecast_24h_intensity_mae_kt": forecast_mae,
        "forecast_24h_intensity_rmse_kt": forecast_rmse,
    }
    metrics.update(_audit_outcomes(records))
    return metrics


def evaluate_track(records: list[dict[str, Any]]) -> dict[str, float | int]:
    errors: list[float] = []
    for record in records:
        for predicted, reference in _paired_storms(record):
            pred_center = predicted["forecast_24h_center"]
            true_center = reference["forecast_24h_center"]
            errors.append(
                haversine_km(
                    float(pred_center["lat"]),
                    float(pred_center["lon"]),
                    float(true_center["lat"]),
                    float(true_center["lon"]),
                )
            )
    mae, rmse = _mae_rmse(errors)
    metrics: dict[str, float | int] = {
        "cases": len(records),
        "storm_instances": len(errors),
        "forecast_24h_track_mae_km": mae,
        "forecast_24h_track_rmse_km": rmse,
    }
    metrics.update(_audit_outcomes(records))
    return metrics


def workflow_cases(path):
    from tc_agent.time_utils import to_time_key

    cases = {}
    for record in _read_jsonl(path):
        time = to_time_key(record["time"])
        for basin, data in record["basins"].items():
            key = (time, basin)
            if key in cases:
                raise ValueError(f"{path}: duplicate basin-time {key}")
            if "data_time_key" in data and data["data_time_key"] != time:
                raise ValueError(f"{path}: inconsistent observation time at {key}")
            cases[key] = _storms(data, "storms")
    return cases


def coordinates(center):
    y, x = float(center["lat"]), float(center["lon"])
    if not (-90 <= y <= 90 and -180 <= x <= 360):
        raise ValueError("Invalid storm coordinates")
    return y, x


def workflow_errors(pred, ref):
    p, t = pred["forecast_24h"], ref["forecast_24h"]
    errors = [abs(float(a["intensity"]["vmax_kt"]) - float(b["intensity"]["vmax_kt"]))
              for a, b in ((pred, ref), (p, t))]
    errors.append(haversine_km(*coordinates(p["center"]), *coordinates(t["center"])))
    if not all(math.isfinite(x) for x in errors):
        raise ValueError("Non-finite downstream error")
    return errors


def evaluate_workflows(reference, paths, threshold_km, subset_path=None):
    truth = workflow_cases(reference)
    eligible = {}
    for key, storms in truth.items():
        for storm in storms:
            if not isinstance(storm["eligible"], bool):
                raise ValueError("Reference eligibility must be boolean")
            if storm["eligible"]:
                sid = storm["storm_id"]
                uid = (*key, sid)
                if not sid or uid in eligible:
                    raise ValueError(f"Missing or duplicate reference ID at {key}")
                eligible[uid] = storm
    if not eligible:
        raise ValueError("No eligible reference instances")

    matches = {}
    for path in paths:
        name = Path(path).stem
        if name in matches:
            raise ValueError("Use unique workflow file stems")
        cases = workflow_cases(path)
        if cases.keys() != truth.keys():
            raise ValueError(f"{path}: expected the same basin-times as the reference")
        hits = matches[name] = {}
        for key, refs in truth.items():
            preds = cases[key]
            if not preds or not refs:
                continue
            distances = np.array([
                [haversine_km(*coordinates(p["center"]), *coordinates(t["center"]))
                 for t in refs] for p in preds])
            for i, j in zip(*linear_sum_assignment(distances)):
                if distances[i, j] <= threshold_km and refs[j]["eligible"]:
                    hits[(*key, refs[j]["storm_id"])] = preds[i]

    common = sorted(set(eligible).intersection(*matches.values()))
    if not common:
        raise ValueError("No storms matched by all workflows")
    results = {}
    for name, hits in matches.items():
        errors = [workflow_errors(hits[k], eligible[k]) for k in common]
        current, intensity, track = np.mean(errors, axis=0).tolist()
        results[name] = {"matched": len(hits), "coverage_pct": 100 * len(hits) / len(eligible),
                         "current_intensity_mae_kt": current, "forecast_24h_intensity_mae_kt": intensity,
                         "forecast_24h_track_mae_km": track}
    if subset_path:
        if subset_path.resolve() in {p.resolve() for p in [reference, *paths]}:
            raise ValueError("Subset output cannot overwrite an input")
        subset_path.write_text(json.dumps(common, indent=2), encoding="utf-8")
    return {"basin_times": len(truth), "eligible": len(eligible), "common": len(common),
            "threshold_km": threshold_km, "workflows": results}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("detection", "intensity", "track", "workflow"), required=True)
    parser.add_argument("--input", type=Path, required=True, help="Result JSONL file.")
    parser.add_argument(
        "--threshold-km",
        type=float,
        default=300.0,
        help="Detection matching threshold; used for detection and workflow coverage.",
    )
    parser.add_argument("--workflows", type=Path, nargs=4, help="Four workflow JSONL files for Table 5.")
    parser.add_argument("--common-subset", type=Path, help="Save shared reference IDs as JSON.")
    args = parser.parse_args()

    if args.task in ("detection", "workflow") and not (0 < args.threshold_km < math.inf):
        parser.error("--threshold-km must be positive and finite")
    try:
        if args.task == "workflow":
            if not args.workflows:
                parser.error("Workflow evaluation requires --workflows")
            print(json.dumps(evaluate_workflows(args.input, args.workflows, args.threshold_km,
                                                args.common_subset), indent=2, allow_nan=False))
            return
        records = _read_jsonl(args.input)
        if args.task == "detection":
            metrics = evaluate_detection(records, threshold_km=args.threshold_km)
        elif args.task == "intensity":
            metrics = evaluate_intensity(records)
        else:
            metrics = evaluate_track(records)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(f"{args.input} ({args.task}): {exc}")
    serializable = {
        key: None if isinstance(value, float) and math.isnan(value) else value
        for key, value in metrics.items()
    }
    print(json.dumps(serializable, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

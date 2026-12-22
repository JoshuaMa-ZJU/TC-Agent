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

from tc_agent.geo import BASIN_BOUNDS, haversine_km, validate_coordinates
from tc_agent.time_utils import to_time_key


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
    count = data.get("tc_count")
    if type(count) is not int or count < 0:
        raise ValueError("tc_count must be a nonnegative integer")
    items = _storms(data, "detections")
    if count != len(items):
        raise ValueError(f"tc_count={count} but received {len(items)} detections")
    return [validate_coordinates(d["center_lat"], d["center_lon"]) for d in items], count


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


def _case_index(records):
    cases = {}
    for index, record in enumerate(records, 1):
        time, basin = record.get("time"), record.get("basin")
        if not isinstance(time, str) or not time.strip() or not isinstance(basin, str):
            raise ValueError(f"Record {index}: time and basin are required")
        basin = basin.strip().upper()
        if basin not in BASIN_BOUNDS:
            raise ValueError(f"Record {index}: invalid basin {basin!r}")
        key = (to_time_key(time), basin)
        if key in cases:
            raise ValueError(f"Record {index}: duplicate basin-time {key}")
        cases[key] = record
    return cases


def _manifest_coverage(records, manifest, task, metrics):
    cases, refs = _case_index(records), _case_index(manifest)
    if not refs:
        raise ValueError("Empty reference manifest")
    extra = cases.keys() - refs.keys()
    if extra:
        raise ValueError(f"Unexpected basin-time outside reference manifest: {min(extra)}")
    expected = 0
    missing_ids = 0
    for key, ref in refs.items():
        if task == "detection":
            expected += 1
            continue
        ids = ref.get("storm_ids")
        if (not isinstance(ids, list) or not all(isinstance(i, str) and i.strip() for i in ids)
                or len(set(ids)) != len(ids)):
            raise ValueError(f"{key}: expected a list of unique storm_ids in reference manifest")
        expected += len(ids)
        if key in cases:
            actual = {str(t["storm_id"]) for t in _storms(_result(cases[key], "gt"), "storms")}
            unexpected = actual.difference(ids)
            if unexpected:
                raise ValueError(f"{key}: unexpected storm ID {min(unexpected)}")
            missing_ids += len(ids) - len(actual)
    total = metrics["audit_count"]
    coverage = total / expected if expected else None
    missing = refs.keys() - cases.keys()
    if missing or missing_ids:
        raise ValueError(
            f"Incomplete test set: {len(missing)} missing basin-times, "
            f"{missing_ids} missing storms within supplied cases. "
            f"File audit coverage: {total}/{metrics['audit_expected_file']}. "
            f"Test audit coverage: {total}/{expected}."
        )
    return {"audit_expected_test": expected, "audit_coverage_test": coverage}


def _audit_outcomes(records, *, detection):
    records = list(records)
    enabled = any("physics_audit" in r for r in records)
    counts = Counter()
    expected = 0
    if enabled:
        _case_index(records)
    for index, record in enumerate(records, 1):
        pred = _result(record, "pred")
        ids = set() if detection else {str(s["storm_id"]) for s in pred["storms"]}
        size = 1 if detection else len(ids)
        expected += size
        if not enabled:
            continue
        audit = record.get("physics_audit", [])
        items = [audit] if isinstance(audit, dict) else audit
        if not isinstance(items, list) or len(items) != size:
            raise ValueError(f"Record {index}: expected {size} audit entries")
        for item in items:
            if not isinstance(item, dict) or item.get("outcome") not in ("pass", "improved", "harmed"):
                raise ValueError(f"Record {index}: invalid audit outcome")
            if not detection:
                sid = str(item.get("storm_id", ""))
                if sid not in ids:
                    raise ValueError(f"Record {index}: missing, unexpected or duplicate audit ID {sid!r}")
                ids.remove(sid)
            counts[item["outcome"]] += 1
    total = sum(counts.values())
    result = {"audit_count": total, "audit_expected_file": expected,
              "audit_coverage_file": total / expected if expected else math.nan,
              "audit_expected_test": None, "audit_coverage_test": None}
    for outcome in ("pass", "improved", "harmed"):
        result[f"{outcome}_count"] = counts[outcome]
        result[f"{outcome}_rate"] = counts[outcome] / total if total else math.nan
    result["net_correction_rate"] = (
        (counts["improved"] - counts["harmed"]) / total if total else math.nan
    )
    return result


def _matches(predicted, reference, threshold_km):
    if not predicted or not reference:
        return {}
    distances = np.array([[haversine_km(*p, *t) for t in reference] for p in predicted])
    return {j: float(distances[i, j]) for i, j in zip(*linear_sum_assignment(distances))
            if distances[i, j] <= threshold_km}


def evaluate_detection(
    records: list[dict[str, Any]], threshold_km: float = 300.0
) -> dict[str, float | int | None]:
    """Evaluate count, detection, and localization."""

    count_errors: list[float] = []
    localization_errors: list[float] = []
    true_positive = false_positive = false_negative = 0

    for index, record in enumerate(records, 1):
        try:
            predicted, pred_count = _detections(_result(record, "pred"))
            reference, true_count = _detections(_result(record, "gt"))
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"Detection record {index}: {exc}") from exc
        count_errors.append(float(pred_count - true_count))

        accepted = _matches(predicted, reference, threshold_km).values()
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
    metrics: dict[str, float | int | None] = {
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
    metrics.update(_audit_outcomes(records, detection=True))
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


def evaluate_intensity(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    current_errors: list[float] = []
    forecast_errors: list[float] = []
    for record in records:
        for predicted, reference in _paired_storms(record):
            current_errors.append(_wind(predicted, "current") - _wind(reference, "current"))
            forecast_errors.append(_wind(predicted, "forecast_24h") - _wind(reference, "forecast_24h"))
    current_mae, current_rmse = _mae_rmse(current_errors)
    forecast_mae, forecast_rmse = _mae_rmse(forecast_errors)
    metrics: dict[str, float | int | None] = {
        "cases": len(records),
        "storm_instances": len(current_errors),
        "current_intensity_mae_kt": current_mae,
        "current_intensity_rmse_kt": current_rmse,
        "forecast_24h_intensity_mae_kt": forecast_mae,
        "forecast_24h_intensity_rmse_kt": forecast_rmse,
    }
    metrics.update(_audit_outcomes(records, detection=False))
    return metrics


def evaluate_track(records: list[dict[str, Any]]) -> dict[str, float | int | None]:
    errors: list[float] = []
    for record in records:
        for predicted, reference in _paired_storms(record):
            pred_center = predicted["forecast_24h_center"]
            true_center = reference["forecast_24h_center"]
            errors.append(haversine_km(*coordinates(pred_center), *coordinates(true_center)))
    mae, rmse = _mae_rmse(errors)
    metrics: dict[str, float | int | None] = {
        "cases": len(records),
        "storm_instances": len(errors),
        "forecast_24h_track_mae_km": mae,
        "forecast_24h_track_rmse_km": rmse,
    }
    metrics.update(_audit_outcomes(records, detection=False))
    return metrics


def workflow_cases(path):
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
            for storm in cases[key]:
                coordinates(storm["center"])
    return cases


def coordinates(center):
    return validate_coordinates(center["lat"], center["lon"])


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


def _changes(pairs):
    if not pairs:
        return {"count": 0}
    before, after = np.asarray(pairs).T
    improved = int(np.sum(after < before))
    harmed = int(np.sum(after > before))
    return {"count": len(pairs), "before_mean": float(before.mean()),
            "after_mean": float(after.mean()), "improved": improved,
            "harmed": harmed, "equal_error": len(pairs) - improved - harmed,
            "net_correction_rate": (improved - harmed) / len(pairs)}


def recompute_audit(before, after, task, threshold_km=300.0):
    """Compare paired errors independently of stored outcome labels."""
    old, new = _case_index(before), _case_index(after)
    if old.keys() != new.keys():
        raise ValueError("Different basin-times before and after auditing")
    errors = {}
    if task == "detection":
        errors = {"count_absolute": [], "misses_plus_false_alarms": [], "localization_km": []}
    for key, current in new.items():
        previous = old[key]
        if task == "detection":
            refs, n = _detections(_result(current, "gt"))
            if sorted(refs) != sorted(_detections(_result(previous, "gt"))[0]):
                raise ValueError(f"Different detection references at {key}")
            preds = [_detections(_result(r, "pred"))[0] for r in (previous, current)]
            first, last = [_matches(p, refs, threshold_km) for p in preds]
            errors["count_absolute"].append([abs(len(p) - n) for p in preds])
            errors["misses_plus_false_alarms"].append(
                [len(p) + n - 2 * len(m) for p, m in zip(preds, (first, last))])
            for j in first.keys() & last.keys():
                errors["localization_km"].append((first[j], last[j]))
            continue
        initial = {str(t["storm_id"]): (p, t) for p, t in _paired_storms(previous)}
        for pred, truth in _paired_storms(current):
            sid = str(truth["storm_id"])
            prior, ref = initial.pop(sid, (None, None))
            if ref != truth:
                raise ValueError(f"Different reference at {key}, storm {sid}")
            if task == "track":
                center = coordinates(truth["forecast_24h_center"])
                errors.setdefault("track_km", []).append([
                    haversine_km(*coordinates(p["forecast_24h_center"]), *center)
                    for p in (prior, pred)])
            else:
                for period in ("current", "forecast_24h"):
                    errors.setdefault(period + "_kt", []).append([
                        abs(_wind(p, period) - _wind(truth, period)) for p in (prior, pred)])
        if initial:
            raise ValueError(f"Missing storms after auditing at {key}")
    return {name: _changes(pairs) for name, pairs in errors.items()}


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
    parser.add_argument("--workflows", type=Path, nargs=4, help="Four workflow JSONL files for evaluation on shared matches.")
    parser.add_argument("--common-subset", type=Path, help="Save shared reference IDs as JSON.")
    parser.add_argument("--before", type=Path, help="Pre-audit JSONL for paired error comparison.")
    parser.add_argument("--reference-manifest", type=Path,
                        help="Independent task-specific JSONL list of expected test cases.")
    args = parser.parse_args()
    if args.reference_manifest and args.task == "workflow":
        parser.error("Workflow evaluation already uses --input as its reference")
    if args.reference_manifest and args.reference_manifest.resolve() == args.input.resolve():
        parser.error("Use an independent reference manifest")
    if args.before and args.task == "workflow":
        parser.error("--before requires a single task")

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
        if args.reference_manifest:
            metrics.update(_manifest_coverage(
                records, _read_jsonl(args.reference_manifest), args.task, metrics))
        if args.before:
            metrics["recomputed"] = recompute_audit(
                _read_jsonl(args.before), records, args.task, args.threshold_km)
    except (OSError, ValueError, TypeError, KeyError, OverflowError) as exc:
        parser.error(f"{args.input} ({args.task}): {exc}")
    serializable = {
        key: None if isinstance(value, float) and math.isnan(value) else value
        for key, value in metrics.items()
    }
    print(json.dumps(serializable, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

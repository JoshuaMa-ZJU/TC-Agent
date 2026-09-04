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
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number} of {path}") from exc
    return records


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


def _center(storm: dict[str, Any]) -> tuple[float, float]:
    if "current_center" in storm:
        center = storm["current_center"]
        return float(center["lat"]), float(center["lon"])
    if "center" in storm:
        center = storm["center"]
        return float(center["lat"]), float(center["lon"])
    if "center_lat" in storm and "center_lon" in storm:
        return float(storm["center_lat"]), float(storm["center_lon"])
    if "lat" in storm and "lon" in storm:
        return float(storm["lat"]), float(storm["lon"])
    storm_id = storm.get("storm_id", "<unknown>")
    raise ValueError(
        f"Storm {storm_id} has no center coordinates; localization metrics "
        "require lat/lon, center_lat/center_lon, center, or current_center."
    )


def evaluate_detection(
    records: list[dict[str, Any]], threshold_km: float = 300.0
) -> dict[str, float | int]:
    """Evaluate count, detection, and localization using paper-aligned matching."""

    count_errors: list[float] = []
    localization_errors: list[float] = []
    true_positive = false_positive = false_negative = 0

    for record in records:
        pred = record.get("pred", {})
        truth = record.get("gt", {})
        predicted = list(pred.get("current_tcs", []))
        reference = list(truth.get("current_tcs", []))
        pred_count = int(pred.get("current_tc_count", len(predicted)))
        true_count = int(truth.get("current_tc_count", len(reference)))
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
                    haversine_km(*_center(pred_storm), *_center(true_storm))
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
        "f1": f1,
        "localization_mae_km": localization_mae,
        "localization_rmse_km": localization_rmse,
        "matched_centers": true_positive,
        "threshold_km": threshold_km,
    }
    metrics.update(_audit_outcomes(records))
    return metrics


def _paired_storms(record: dict[str, Any]) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    predicted = list(record.get("pred", {}).get("storms", []))
    reference = list(record.get("gt", {}).get("storms", []))
    reference_by_id = {
        str(storm["storm_id"]): storm for storm in reference if storm.get("storm_id")
    }
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    for index, pred_storm in enumerate(predicted):
        storm_id = str(pred_storm.get("storm_id", ""))
        true_storm = reference_by_id.get(storm_id)
        if true_storm is None and index < len(reference):
            true_storm = reference[index]
        if true_storm is not None:
            pairs.append((pred_storm, true_storm))
    return pairs


def evaluate_intensity(records: list[dict[str, Any]]) -> dict[str, float | int]:
    current_errors: list[float] = []
    forecast_errors: list[float] = []
    for record in records:
        for predicted, reference in _paired_storms(record):
            current_errors.append(
                float(predicted["current_vmax_kt"]) - float(reference["current_vmax_kt"])
            )
            forecast_errors.append(
                float(predicted["forecast_24h_vmax_kt"])
                - float(reference["forecast_24h_vmax_kt"])
            )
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("detection", "intensity", "track"), required=True)
    parser.add_argument("--input", type=Path, required=True, help="Result JSONL file.")
    parser.add_argument(
        "--threshold-km",
        type=float,
        default=300.0,
        help="Detection matching threshold; used only for detection.",
    )
    args = parser.parse_args()

    records = _read_jsonl(args.input)
    if args.task == "detection":
        metrics = evaluate_detection(records, threshold_km=args.threshold_km)
    elif args.task == "intensity":
        metrics = evaluate_intensity(records)
    else:
        metrics = evaluate_track(records)
    serializable = {
        key: None if isinstance(value, float) and math.isnan(value) else value
        for key, value in metrics.items()
    }
    print(json.dumps(serializable, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

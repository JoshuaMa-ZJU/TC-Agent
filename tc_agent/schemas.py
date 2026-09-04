"""Typed shared-state schema for the lifecycle workflow."""

from __future__ import annotations

from typing import Any, TypedDict


class WorkflowState(TypedDict, total=False):
    input_time: str
    requested_time_key: str
    basins: list[str]
    mode: str
    data: dict[str, Any]
    detections: dict[str, Any]
    detection_checks: dict[str, Any]
    intensities: dict[str, Any]
    intensity_checks: dict[str, Any]
    tracks: dict[str, Any]
    track_checks: dict[str, Any]
    final_output: dict[str, Any]
    logs: list[str]
    evidence_trace: list[dict[str, Any]]
    reasoning_trace: list[dict[str, Any]]

"""LangGraph definition for the ordered TC lifecycle workflow."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, StateGraph

from .agents import (
    data_node,
    detection_node,
    detection_physics_node,
    intensity_node,
    intensity_physics_node,
    aggregate_node,
    track_node,
    track_physics_node,
)
from .schemas import WorkflowState


def build_graph():
    """Compile the online data-to-forecast workflow described in the paper."""

    graph = StateGraph(WorkflowState)
    graph.add_node("data_agent", data_node)
    graph.add_node("detection_agent", detection_node)
    graph.add_node("detection_physics_agent", detection_physics_node)
    graph.add_node("intensity_agent", intensity_node)
    graph.add_node("intensity_physics_agent", intensity_physics_node)
    graph.add_node("track_agent", track_node)
    graph.add_node("track_physics_agent", track_physics_node)
    graph.add_node("aggregator", aggregate_node)

    graph.set_entry_point("data_agent")
    graph.add_edge("data_agent", "detection_agent")
    graph.add_edge("detection_agent", "detection_physics_agent")
    graph.add_edge("detection_physics_agent", "intensity_agent")
    graph.add_edge("intensity_agent", "intensity_physics_agent")
    graph.add_edge("intensity_physics_agent", "track_agent")
    graph.add_edge("track_agent", "track_physics_agent")
    graph.add_edge("track_physics_agent", "aggregator")
    graph.add_edge("aggregator", END)
    return graph.compile()


def run_workflow(time: str, basins: list[str] | None = None, mode: str | None = None) -> dict[str, Any]:
    app = build_graph()
    state: WorkflowState = {"input_time": time, "logs": []}
    if basins:
        state["basins"] = basins
    if mode:
        state["mode"] = mode
    result = app.invoke(state)
    return result["final_output"]

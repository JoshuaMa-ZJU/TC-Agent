"""Tropical cyclone LangGraph agent workflow."""

__all__ = ["build_graph", "run_workflow"]

def __getattr__(name: str):
    if name in __all__:
        from . import graph

        return getattr(graph, name)
    raise AttributeError(name)

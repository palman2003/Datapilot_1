from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State threaded through the LangGraph graph for one analysis run."""

    messages: Annotated[list, add_messages]
    session_id: str
    iterations: int

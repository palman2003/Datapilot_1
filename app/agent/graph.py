"""
The core agentic loop, built with LangGraph.

Graph shape:

    START -> agent -> (conditional) -> tools -> agent -> ... -> END
                    \\-> END (when the model stops calling tools,
                              or the iteration cap is hit)

`agent` is the reasoning node: the Qwen LLM, with all data-analysis
tools bound to it, looks at the conversation so far and either calls
one/more tools or produces a final natural-language report.

`tools` is the acting node: it executes whatever tool call(s) the LLM
just requested (via LangGraph's prebuilt ToolNode) and appends the
results back onto the message list as ToolMessages, which the `agent`
node sees on its next turn. This request -> act -> observe -> request
cycle is what makes the system "agentic" rather than a fixed pipeline.
"""
from __future__ import annotations

from langchain_core.messages import SystemMessage
from langgraph.graph import END, StateGraph
from langgraph.prebuilt import ToolNode

from app.agent.prompts import SYSTEM_PROMPT
from app.agent.state import AgentState
from app.agent.tools import ALL_TOOLS
from app.config import settings
from app.llm import get_llm

_llm = get_llm().bind_tools(ALL_TOOLS)
_tool_node = ToolNode(ALL_TOOLS)


def agent_node(state: AgentState) -> dict:
    messages = state["messages"]

    # Inject the system prompt once, at the start of the conversation.
    if not any(isinstance(m, SystemMessage) for m in messages):
        system = SystemMessage(
            content=SYSTEM_PROMPT.format(
                session_id=state["session_id"],
                max_iterations=settings.AGENT_MAX_ITERATIONS,
            )
        )
        messages = [system, *messages]

    response = _llm.invoke(messages)
    return {"messages": [response], "iterations": state.get("iterations", 0) + 1}


def should_continue(state: AgentState) -> str:
    last_message = state["messages"][-1]
    hit_cap = state.get("iterations", 0) >= settings.AGENT_MAX_ITERATIONS

    if getattr(last_message, "tool_calls", None) and not hit_cap:
        return "tools"
    return END


def build_graph():
    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", _tool_node)

    graph.set_entry_point("agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


# Compiled once at import time and reused across requests.
datapilot_graph = build_graph()

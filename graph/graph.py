"""
LangGraph graph assembly for the AI Build Planner Agent.

Graph flow:
  discovery_agent
    → market_research_agent
      → requirements_agent
        → architecture_agent
          ← HUMAN INTERRUPT: pick architecture option →
        → data_agent  (parallel)
        → risk_agent  (parallel)
          → delivery_agent
            → output_agent

Human interrupt fires after architecture_agent.
Human picks OPT-A/B/C → graph resumes → data + risk run in parallel → delivery → output.
"""

import os
from typing import Optional

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver

from graph.state import PlannerState
from graph.nodes import (
    make_discovery_node,
    make_market_research_node,
    make_requirements_node,
    make_architecture_node,
    make_data_node,
    make_risk_node,
    make_delivery_node,
    make_output_node,
    architecture_review_node,
)
from graph.edges import (
    route_after_architecture,
    route_post_parallel,
)


def build_graph(llm: Optional[ChatOpenAI] = None) -> StateGraph:
    """
    Construct and compile the LangGraph graph.

    Args:
        llm: Optional pre-configured LLM. If None, creates from env.

    Returns:
        Compiled graph with MemorySaver checkpointing.
    """
    if llm is None:
        llm = ChatOpenAI(
            model="gpt-4o",
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    workflow = StateGraph(PlannerState)

    # ── Phase 1 nodes ────────────────────────────────────────────────────────
    workflow.add_node("discovery_agent", make_discovery_node(llm))
    workflow.add_node("market_research_agent", make_market_research_node(llm))
    workflow.add_node("requirements_agent", make_requirements_node(llm))
    workflow.add_node("architecture_agent", make_architecture_node(llm))

    # ── Human review gate ─────────────────────────────────────────────────────
    # After architecture_agent, execution pauses here for the human to pick an option.
    # The Streamlit app calls graph.update_state() to inject chosen_architecture_id,
    # then graph.invoke(None, config) to resume.
    workflow.add_node("architecture_review", architecture_review_node)

    # ── Phase 2 nodes (post-architecture selection) ───────────────────────────
    workflow.add_node("data_agent", make_data_node(llm))
    workflow.add_node("risk_agent", make_risk_node(llm))
    workflow.add_node("delivery_agent", make_delivery_node(llm))
    workflow.add_node("output_agent", make_output_node(llm))

    # ── Entry point ───────────────────────────────────────────────────────────
    workflow.set_entry_point("discovery_agent")

    # ── Phase 1 edges (sequential) ────────────────────────────────────────────
    workflow.add_edge("discovery_agent", "market_research_agent")
    workflow.add_edge("market_research_agent", "requirements_agent")
    workflow.add_edge("requirements_agent", "architecture_agent")
    workflow.add_edge("architecture_agent", "architecture_review")

    # ── Human interrupt happens at architecture_review ─────────────────────────
    # After the human acts, route to Phase 2
    workflow.add_conditional_edges(
        "architecture_review",
        route_after_architecture,
        {
            "data_agent": "data_agent",
            "end": END,
        },
    )

    # ── Phase 2: data and risk run sequentially (both need chosen architecture) ─
    workflow.add_edge("data_agent", "risk_agent")
    workflow.add_edge("risk_agent", "delivery_agent")
    workflow.add_edge("delivery_agent", "output_agent")
    workflow.add_edge("output_agent", END)

    # ── Compile with checkpointing ────────────────────────────────────────────
    memory = MemorySaver()
    return workflow.compile(
        checkpointer=memory,
        interrupt_before=["architecture_review"],
    )


def stream_phase1(
    graph,
    raw_idea: str,
    thread_id: str = "default",
):
    """
    Stream Phase 1 node-by-node, yielding (node_name, state) after each node.

    Stops at the human interrupt before architecture_review.
    The caller captures the last yielded state as the phase1 result.
    """
    config = {"configurable": {"thread_id": thread_id}}
    initial_state: PlannerState = {
        "raw_idea": raw_idea,
        "errors": [],
        "market_findings": [],
        "messages": [],
    }
    for event in graph.stream(initial_state, config=config, stream_mode="updates"):
        node_name = next(iter(event))
        state = graph.get_state(config).values
        yield node_name, state


def stream_phase2(
    graph,
    chosen_architecture_id: str,
    reviewer_notes: str = "",
    thread_id: str = "default",
):
    """
    Resume after human picks an architecture, streaming node-by-node.

    Yields (node_name, state) after each node until the graph completes.
    The caller captures the last yielded state as the final result.
    """
    config = {"configurable": {"thread_id": thread_id}}

    graph.update_state(
        config,
        {
            "chosen_architecture_id": chosen_architecture_id,
            "reviewer_notes": reviewer_notes,
            "review_status": "approved",
        },
        as_node="architecture_review",
    )

    for event in graph.stream(None, config=config, stream_mode="updates"):
        node_name = next(iter(event))
        state = graph.get_state(config).values
        yield node_name, state


def run_phase1(graph, raw_idea: str, thread_id: str = "default") -> PlannerState:
    """Non-streaming convenience wrapper (used by tests)."""
    state = None
    for _, state in stream_phase1(graph, raw_idea, thread_id):
        pass
    return state


def run_phase2(
    graph,
    chosen_architecture_id: str,
    reviewer_notes: str = "",
    thread_id: str = "default",
) -> PlannerState:
    """Non-streaming convenience wrapper (used by tests)."""
    state = None
    for _, state in stream_phase2(graph, chosen_architecture_id, reviewer_notes, thread_id):
        pass
    return state

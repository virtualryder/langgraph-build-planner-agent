"""
Node factory functions for the Build Planner Agent.

Each factory returns a callable that LangGraph will invoke as a graph node.
The LLM is injected via closure so the graph remains serializable.
"""

from typing import Any, Callable

from langchain_openai import ChatOpenAI

from graph.state import PlannerState
from agents.discovery import discovery_agent
from agents.market_research import market_research_agent
from agents.requirements import requirements_agent
from agents.architecture import architecture_agent
from agents.data_agent import data_agent
from agents.risk_agent import risk_agent
from agents.delivery import delivery_agent
from agents.output import output_agent


def make_discovery_node(llm: ChatOpenAI) -> Callable[[PlannerState], dict[str, Any]]:
    def node(state: PlannerState) -> dict[str, Any]:
        return discovery_agent(state, llm)
    node.__name__ = "discovery_agent"
    return node


def make_market_research_node(llm: ChatOpenAI) -> Callable[[PlannerState], dict[str, Any]]:
    def node(state: PlannerState) -> dict[str, Any]:
        return market_research_agent(state, llm)
    node.__name__ = "market_research_agent"
    return node


def make_requirements_node(llm: ChatOpenAI) -> Callable[[PlannerState], dict[str, Any]]:
    def node(state: PlannerState) -> dict[str, Any]:
        return requirements_agent(state, llm)
    node.__name__ = "requirements_agent"
    return node


def make_architecture_node(llm: ChatOpenAI) -> Callable[[PlannerState], dict[str, Any]]:
    def node(state: PlannerState) -> dict[str, Any]:
        return architecture_agent(state, llm)
    node.__name__ = "architecture_agent"
    return node


def make_data_node(llm: ChatOpenAI) -> Callable[[PlannerState], dict[str, Any]]:
    def node(state: PlannerState) -> dict[str, Any]:
        return data_agent(state, llm)
    node.__name__ = "data_agent"
    return node


def make_risk_node(llm: ChatOpenAI) -> Callable[[PlannerState], dict[str, Any]]:
    def node(state: PlannerState) -> dict[str, Any]:
        return risk_agent(state, llm)
    node.__name__ = "risk_agent"
    return node


def make_delivery_node(llm: ChatOpenAI) -> Callable[[PlannerState], dict[str, Any]]:
    def node(state: PlannerState) -> dict[str, Any]:
        return delivery_agent(state, llm)
    node.__name__ = "delivery_agent"
    return node


def make_output_node(llm: ChatOpenAI) -> Callable[[PlannerState], dict[str, Any]]:
    def node(state: PlannerState) -> dict[str, Any]:
        return output_agent(state, llm)
    node.__name__ = "output_agent"
    return node


def architecture_review_node(state: PlannerState) -> dict[str, Any]:
    """
    Passthrough node used as the interrupt target.

    The graph pauses BEFORE this node executes (interrupt_before=["architecture_review"]).
    When the human picks an architecture and the graph resumes, this node simply
    validates that a choice was made and marks the review as complete.
    """
    chosen_id = state.get("chosen_architecture_id", "")
    arch_options = state.get("architecture_options", [])

    if not chosen_id and arch_options:
        # Default to recommended option if no choice made
        recommended = next((o for o in arch_options if o.get("recommended")), arch_options[0])
        chosen_id = recommended.get("id", "OPT-A")

    chosen = next(
        (o for o in arch_options if o.get("id") == chosen_id),
        arch_options[0] if arch_options else {},
    )

    print(f"[Architecture Review] Selected: {chosen_id} — {chosen.get('name', 'Unknown')}")

    return {
        "chosen_architecture_id": chosen_id,
        "chosen_architecture": chosen,
        "review_status": "approved",
        "current_node": "architecture_review",
    }

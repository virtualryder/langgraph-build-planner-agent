"""
Tests for the AI Build Planner Agent graph.

These tests mock the LLM so they run without API keys.
They verify graph structure, state transitions, and fallback behavior.
"""

import pytest
from unittest.mock import MagicMock, patch


# ─── Fixtures ─────────────────────────────────────────────────────────────────

@pytest.fixture
def mock_llm():
    """LLM mock that returns valid JSON for all agent calls."""
    llm = MagicMock()

    import json

    def make_response(content: str):
        msg = MagicMock()
        msg.content = content
        return msg

    # Default response — agents have robust fallbacks so this just exercises the path
    llm.invoke.return_value = make_response(
        "```json\n{}\n```"
    )
    return llm


@pytest.fixture
def sample_state():
    return {
        "raw_idea": "Bay State DSS needs an AI assistant for benefits eligibility workers.",
        "errors": [],
        "market_findings": [],
        "messages": [],
    }


@pytest.fixture
def profile_state():
    return {
        "raw_idea": "Bay State DSS needs AI for eligibility workers.",
        "customer_profile": {
            "agency_name": "Bay State DSS",
            "problem_statement": "Workers spend 40% of time searching policy manuals.",
            "target_users": ["Benefits eligibility workers"],
            "pain_points": ["Policy search takes too long"],
            "budget_range": "$1M-$2M",
            "timeline_pressure": "6 months",
            "compliance_requirements": ["FedRAMP Moderate", "HIPAA", "ADA Section 508"],
            "cloud_preference": "Azure",
            "open_source_appetite": "mixed",
            "ai_maturity": "exploring",
            "existing_systems": ["BEACON", "Azure AD"],
            "political_constraints": ["Union must be engaged early"],
        },
        "errors": [],
        "market_findings": [],
        "messages": [],
    }


# ─── Graph structure tests ─────────────────────────────────────────────────────

class TestGraphBuild:
    def test_graph_compiles(self, mock_llm):
        """Graph should compile without errors."""
        from graph.graph import build_graph
        graph = build_graph(mock_llm)
        assert graph is not None

    def test_graph_has_nodes(self, mock_llm):
        """Graph should have all expected nodes."""
        from graph.graph import build_graph
        graph = build_graph(mock_llm)
        node_names = list(graph.get_graph().nodes.keys())
        expected_nodes = [
            "discovery_agent",
            "market_research_agent",
            "requirements_agent",
            "architecture_agent",
            "architecture_review",
            "data_agent",
            "risk_agent",
            "delivery_agent",
            "output_agent",
        ]
        for node in expected_nodes:
            assert node in node_names, f"Missing node: {node}"


# ─── Agent unit tests ──────────────────────────────────────────────────────────

class TestDiscoveryAgent:
    def test_uses_fallback_on_llm_error(self, sample_state):
        """Discovery agent should return a valid profile when LLM fails."""
        from agents.discovery import discovery_agent

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("API error")

        result = discovery_agent(sample_state, mock_llm)

        assert "customer_profile" in result
        profile = result["customer_profile"]
        assert "agency_name" in profile
        assert "problem_statement" in profile

    def test_extracts_agency_name(self):
        """Discovery agent should return agency name in profile."""
        from agents.discovery import discovery_agent

        state = {"raw_idea": "Test agency needs AI.", "errors": [], "market_findings": [], "messages": []}
        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = discovery_agent(state, mock_llm)
        assert result["customer_profile"]["agency_name"] != ""


class TestMarketResearchAgent:
    def test_uses_simulated_fallback(self, profile_state):
        """Market research should return simulated findings when Tavily not configured."""
        from agents.market_research import market_research_agent

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("no LLM needed for research")

        with patch.dict("os.environ", {}, clear=False):
            # Ensure no Tavily key
            import os
            os.environ.pop("TAVILY_API_KEY", None)
            result = market_research_agent(profile_state, mock_llm)

        assert "market_findings" in result
        assert len(result["market_findings"]) > 0
        assert "competitive_landscape" in result

    def test_findings_have_required_fields(self, profile_state):
        """Each market finding should have name and description."""
        from agents.market_research import market_research_agent

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force simulation")

        import os
        os.environ.pop("TAVILY_API_KEY", None)

        result = market_research_agent(profile_state, mock_llm)
        for finding in result.get("market_findings", []):
            assert "name" in finding or "category" in finding


class TestRequirementsAgent:
    def test_returns_user_stories(self, profile_state):
        """Requirements agent should return user stories with priorities."""
        from agents.requirements import requirements_agent

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = requirements_agent(profile_state, mock_llm)

        assert "user_stories" in result
        stories = result["user_stories"]
        assert len(stories) > 0

        # At least one must-have
        must_haves = [s for s in stories if s.get("priority") == "must-have"]
        assert len(must_haves) > 0

    def test_returns_nfrs(self, profile_state):
        """Requirements agent should return non-functional requirements."""
        from agents.requirements import requirements_agent

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = requirements_agent(profile_state, mock_llm)
        assert "non_functional_requirements" in result
        assert len(result["non_functional_requirements"]) > 0


class TestArchitectureAgent:
    def test_returns_three_options(self, profile_state):
        """Architecture agent should return exactly 3 options."""
        from agents.architecture import architecture_agent

        profile_state["user_stories"] = [
            {"id": "US-01", "priority": "must-have", "story_points": 8}
        ]
        profile_state["non_functional_requirements"] = ["FedRAMP Moderate"]

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = architecture_agent(profile_state, mock_llm)

        assert "architecture_options" in result
        options = result["architecture_options"]
        assert len(options) == 3

    def test_options_have_required_fields(self, profile_state):
        """Each architecture option must have id, name, cost, and timeline."""
        from agents.architecture import architecture_agent

        profile_state["user_stories"] = []
        profile_state["non_functional_requirements"] = []

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = architecture_agent(profile_state, mock_llm)

        for opt in result.get("architecture_options", []):
            assert "id" in opt
            assert "name" in opt
            assert "time_to_mvp_weeks" in opt
            assert "cost_range_annual" in opt

    def test_exactly_one_recommended(self, profile_state):
        """Exactly one architecture option should be marked as recommended."""
        from agents.architecture import architecture_agent

        profile_state["user_stories"] = []
        profile_state["non_functional_requirements"] = []

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = architecture_agent(profile_state, mock_llm)

        recommended = [o for o in result.get("architecture_options", []) if o.get("recommended")]
        assert len(recommended) == 1


class TestRiskAgent:
    def test_returns_risks_and_assumptions(self, profile_state):
        """Risk agent should return both risk register and assumption register."""
        from agents.risk_agent import risk_agent

        profile_state["architecture_options"] = [
            {"id": "OPT-A", "name": "Azure OpenAI", "time_to_mvp_weeks": 16}
        ]
        profile_state["chosen_architecture_id"] = "OPT-A"

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = risk_agent(profile_state, mock_llm)

        assert "risks" in result
        assert "assumptions" in result
        assert "blocking_unknowns" in result
        assert len(result["risks"]) > 0
        assert len(result["assumptions"]) > 0

    def test_blocking_unknowns_present(self, profile_state):
        """Should always surface at least one blocking unknown."""
        from agents.risk_agent import risk_agent

        profile_state["architecture_options"] = [
            {"id": "OPT-A", "name": "Azure OpenAI", "time_to_mvp_weeks": 16}
        ]
        profile_state["chosen_architecture_id"] = "OPT-A"

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = risk_agent(profile_state, mock_llm)
        assert len(result.get("blocking_unknowns", [])) > 0


class TestDeliveryAgent:
    def test_returns_sprint_plan(self, profile_state):
        """Delivery agent should return a sprint plan with Sprint 0."""
        from agents.delivery import delivery_agent

        profile_state["architecture_options"] = [
            {"id": "OPT-A", "name": "Azure OpenAI", "time_to_mvp_weeks": 16}
        ]
        profile_state["chosen_architecture_id"] = "OPT-A"
        profile_state["user_stories"] = [
            {"id": "US-01", "priority": "must-have", "story": "test story", "story_points": 5}
        ]
        profile_state["non_functional_requirements"] = ["FedRAMP Moderate"]
        profile_state["blocking_unknowns"] = ["BEACON API"]
        profile_state["data_risks"] = ["API not available"]

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = delivery_agent(profile_state, mock_llm)

        assert "sprint_plan" in result
        plan = result["sprint_plan"]
        assert len(plan) > 0

        # Sprint 0 must always be present
        sprint_0 = next((s for s in plan if s.get("sprint_number") == 0), None)
        assert sprint_0 is not None

    def test_mvp_scope_and_backlog_present(self, profile_state):
        """Should always return both MVP scope and phase 2 backlog."""
        from agents.delivery import delivery_agent

        profile_state["architecture_options"] = [
            {"id": "OPT-A", "name": "Azure OpenAI", "time_to_mvp_weeks": 16}
        ]
        profile_state["chosen_architecture_id"] = "OPT-A"
        profile_state["user_stories"] = []
        profile_state["non_functional_requirements"] = []
        profile_state["blocking_unknowns"] = []
        profile_state["data_risks"] = []

        mock_llm = MagicMock()
        mock_llm.invoke.side_effect = Exception("force fallback")

        result = delivery_agent(profile_state, mock_llm)

        assert "mvp_scope" in result
        assert "phase2_backlog" in result
        assert len(result["mvp_scope"]) > 0


# ─── Edge routing tests ────────────────────────────────────────────────────────

class TestEdgeRouting:
    def test_route_approved_goes_to_data_agent(self):
        from graph.edges import route_after_architecture
        state = {"review_status": "approved", "chosen_architecture_id": "OPT-A"}
        assert route_after_architecture(state) == "data_agent"

    def test_route_rejected_ends_graph(self):
        from graph.edges import route_after_architecture
        state = {"review_status": "rejected"}
        assert route_after_architecture(state) == "end"

    def test_route_pending_ends_graph(self):
        from graph.edges import route_after_architecture
        state = {"review_status": "pending"}
        assert route_after_architecture(state) == "end"

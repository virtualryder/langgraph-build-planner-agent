"""
AI Product Requirements & Build Planner Agent — LangGraph State Definition

Models a complete customer engagement lifecycle:
  discovery → market research → requirements → architecture options →
  data/API mapping → risk/assumptions → [HUMAN picks architecture] →
  sprint plan → full artifact package

Every field is optional (total=False) — nodes return partial state updates.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal, Optional, TypedDict
import operator


# ─── Sub-schemas ──────────────────────────────────────────────────────────────

class CustomerProfile(TypedDict, total=False):
    """Structured output from the discovery agent."""
    agency_name: str
    agency_type: str                    # "state" | "federal" | "local" | "tribal"
    primary_sponsor: str                # Title of person requesting this
    problem_statement: str              # In their words
    target_users: list[str]             # ["Benefits eligibility workers", "Supervisors"]
    user_count_estimate: int            # How many people will use this
    citizen_impact_estimate: int        # Citizens ultimately served
    success_definition: str             # What does success look like in 90 days?
    current_state: str                  # How is this done today?
    pain_points: list[str]              # Specific frustrations with current state
    existing_systems: list[str]         # ["BEACON legacy system", "Salesforce", ...]
    data_available: list[str]           # What data exists today
    budget_range: str                   # "< $500K" | "$500K-$2M" | "$2M-$10M" | "> $10M"
    timeline_pressure: str              # "ASAP" | "6 months" | "12 months" | "flexible"
    political_constraints: list[str]    # Org/political constraints to navigate
    compliance_requirements: list[str]  # ["FedRAMP Moderate", "FISMA", "ADA 508", ...]
    cloud_preference: str               # "AWS" | "Azure" | "GCP" | "on-prem" | "no preference"
    open_source_appetite: str           # "yes" | "no" | "mixed"
    ai_maturity: str                    # "none" | "exploring" | "pilot" | "scaling"


class MarketFinding(TypedDict, total=False):
    """A competitive or market research finding."""
    category: str               # "existing_solution" | "failed_attempt" | "relevant_api" | "dataset" | "regulation"
    name: str
    description: str
    relevance: str              # Why this matters to the customer
    url: str
    build_vs_buy_signal: str    # "buy" | "build" | "neutral"


class UserStory(TypedDict, total=False):
    """A single user story with acceptance criteria."""
    id: str                     # "US-01"
    persona: str                # "Benefits eligibility worker"
    story: str                  # "As a ... I want ... so that ..."
    acceptance_criteria: list[str]
    priority: Literal["must-have", "should-have", "nice-to-have"]
    sprint: int                 # Which sprint this targets
    story_points: int


class ArchitectureOption(TypedDict, total=False):
    """One of 2-3 proposed architecture approaches."""
    id: str                         # "OPT-A"
    name: str                       # "FedRAMP SaaS + RAG"
    summary: str                    # One-sentence description
    components: list[str]           # ["Azure OpenAI", "pgvector", "FastAPI", ...]
    build_vs_buy: str               # "mostly-buy" | "mostly-build" | "balanced"
    time_to_mvp_weeks: int
    cost_range_annual: str          # "$150K-$300K/year"
    compliance_posture: str         # How well it meets compliance requirements
    strengths: list[str]
    weaknesses: list[str]
    risk_level: Literal["low", "medium", "high"]
    recommended: bool               # Agent's recommendation


class Assumption(TypedDict, total=False):
    """A hidden assumption made explicit with a confidence score."""
    id: str                     # "ASM-01"
    assumption: str             # "Real-time data feed from BEACON is available via API"
    category: str               # "technical" | "organizational" | "data" | "regulatory"
    confidence: Literal["high", "medium", "low", "unknown"]
    if_wrong_impact: str        # What happens if this assumption is false
    validation_action: str      # How to validate before sprint 1
    blocks_sprint: Optional[int]  # Which sprint is blocked until validated


class Risk(TypedDict, total=False):
    """A project risk with mitigation plan."""
    id: str
    risk: str
    category: str               # "technical" | "organizational" | "regulatory" | "data" | "vendor"
    likelihood: Literal["low", "medium", "high"]
    impact: Literal["low", "medium", "high"]
    mitigation: str
    owner: str                  # Role responsible for mitigation
    early_warning_sign: str     # What to watch for


class Sprint(TypedDict, total=False):
    """A single sprint in the MVP delivery plan."""
    sprint_number: int
    weeks: str                  # "Weeks 1-2"
    theme: str                  # "Foundation & integrations"
    goals: list[str]
    deliverables: list[str]
    dependencies: list[str]     # What must be true before this sprint starts
    user_stories: list[str]     # US-IDs included in this sprint


class DataSource(TypedDict, total=False):
    """A data source or API dependency."""
    name: str
    type: str                   # "database" | "API" | "file" | "stream" | "manual"
    owner: str                  # Who controls this data
    access_method: str          # How to get it
    pii_sensitivity: str        # "none" | "pii" | "sensitive-pii" | "cui"
    availability: str           # "available now" | "needs procurement" | "needs development"
    estimated_volume: str
    compliance_notes: str


# ─── Main State ───────────────────────────────────────────────────────────────

class PlannerState(TypedDict, total=False):
    """Central state for the Build Planner Agent graph."""

    # ── Inputs ────────────────────────────────────────────────────────────────
    raw_idea: str                   # Free-text idea from the customer
    uploaded_docs: list[str]        # Paths to any uploaded documents
    engagement_context: str         # Any notes from the account team

    # ── Discovery Agent ───────────────────────────────────────────────────────
    customer_profile: CustomerProfile
    discovery_summary: str          # Narrative summary of customer situation
    clarifying_questions_answered: bool

    # ── Market Research Agent (Tavily) ────────────────────────────────────────
    market_findings: Annotated[list[MarketFinding], operator.add]
    competitive_landscape: str      # Narrative synthesis
    build_vs_buy_recommendation: str
    relevant_vendors: list[dict]
    relevant_apis: list[dict]
    tavily_citations: list[dict]

    # ── Requirements Agent ────────────────────────────────────────────────────
    user_stories: list[UserStory]
    success_metrics: list[dict]     # [{"metric": "Case processing time", "baseline": "47min", "target": "12min"}]
    non_functional_requirements: list[str]  # Performance, security, accessibility

    # ── Architecture Agent ────────────────────────────────────────────────────
    architecture_options: list[ArchitectureOption]
    architecture_summary: str       # Narrative explaining the options

    # ── Data Agent ────────────────────────────────────────────────────────────
    data_sources: list[DataSource]
    api_dependencies: list[dict]
    data_risks: list[str]
    data_summary: str

    # ── Risk / Assumption Agent ───────────────────────────────────────────────
    assumptions: list[Assumption]
    risks: list[Risk]
    risk_summary: str
    blocking_unknowns: list[str]    # Must resolve before sprint 1

    # ── Human Review Gate ─────────────────────────────────────────────────────
    chosen_architecture_id: str     # Which option the human chose
    chosen_architecture: ArchitectureOption
    reviewer_notes: str
    review_status: Literal["pending", "approved", "revision_requested"]

    # ── Delivery Agent ────────────────────────────────────────────────────────
    sprint_plan: list[Sprint]
    mvp_scope: list[str]            # What's in vs. out of MVP
    phase2_backlog: list[str]       # What's explicitly deferred
    team_composition: list[dict]    # [{"role": "ML Engineer", "allocation": "1.0 FTE", "duration": "6 months"}]
    total_duration_weeks: int
    delivery_summary: str

    # ── Output Agent ─────────────────────────────────────────────────────────
    executive_brief_md: str         # 1-page sponsor brief
    prd_md: str                     # Full PRD with user stories
    adr_md: str                     # Architecture Decision Record
    sprint_plan_md: str             # Sprint-by-sprint delivery plan
    final_package_md: str           # Complete engagement artifact
    final_package_html: str

    # ── Graph control ─────────────────────────────────────────────────────────
    current_node: str
    errors: Annotated[list[str], operator.add]
    messages: Annotated[list[Any], operator.add]

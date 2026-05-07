"""
Delivery Agent — MVP sprint plan based on the approved architecture.

Runs AFTER the human picks an architecture option.
Sprint plan is scoped to what's realistic given:
  - Chosen architecture's timeline
  - Must-have user stories
  - Blocking assumptions
  - Team composition
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import PlannerState


DELIVERY_PROMPT = """You are a delivery lead for a government AI engagement.
Create a realistic sprint plan for the MVP based on the chosen architecture.

CHOSEN ARCHITECTURE: {architecture_name}
TIME TO MVP: {time_to_mvp_weeks} weeks
MUST-HAVE USER STORIES:
{must_have_stories}

BLOCKING UNKNOWNS (must resolve in Sprint 0):
{blocking_unknowns}

DATA RISKS:
{data_risks}

KEY NFRs:
{key_nfrs}

Create:
1. Sprint 0 (2 weeks) — always: environment setup, validating blocking assumptions, stakeholder alignment
2. Sprints 1-N — feature delivery
3. Final sprint — hardening, UAT, go-live prep

Also specify:
- What is explicitly IN scope for MVP
- What is explicitly OUT of scope (phase 2 backlog)
- Recommended team composition

Be realistic about government constraints:
- Procurement of any new tools takes 4-6 weeks
- ATO process runs in parallel, not after
- Change management and training are deliverables, not afterthoughts

Return JSON:
{{
  "sprint_plan": [
    {{
      "sprint_number": 0,
      "weeks": "Weeks 1-2",
      "theme": "Foundation & Risk Validation",
      "goals": [
        "Validate BEACON API timeline with Agency IT",
        "Confirm FedRAMP ATO inheritance path with state CISO",
        "Establish Azure Government environment",
        "Begin union engagement"
      ],
      "deliverables": [
        "Environment provisioned and access granted",
        "BEACON API timeline confirmed (or fallback approach selected)",
        "ATO inheritance path confirmed",
        "Project charter signed"
      ],
      "dependencies": [],
      "user_stories": []
    }}
  ],
  "mvp_scope": [
    "Policy Q&A with citations (US-01)",
    "Case file summarization (US-02)",
    "Eligibility pre-check (US-03)",
    "Audit trail and logging (US-04)"
  ],
  "phase2_backlog": [
    "Similar case suggestions (US-05) — requires anonymization pipeline",
    "Mobile interface",
    "Supervisor analytics dashboard"
  ],
  "team_composition": [
    {{"role": "AI/ML Engineer", "allocation": "1.0 FTE", "duration": "16 weeks", "notes": "RAG pipeline, LLM integration"}},
    {{"role": "Backend Engineer", "allocation": "1.0 FTE", "duration": "16 weeks", "notes": "API development, BEACON integration"}},
    {{"role": "Frontend Engineer", "allocation": "0.5 FTE", "duration": "12 weeks", "notes": "Worker UI"}},
    {{"role": "Product Manager", "allocation": "0.5 FTE", "duration": "16 weeks", "notes": "Story refinement, UAT coordination"}},
    {{"role": "Solution Architect", "allocation": "0.25 FTE", "duration": "16 weeks", "notes": "Technical oversight, ATO support"}},
    {{"role": "Change Management Lead", "allocation": "0.5 FTE", "duration": "12 weeks", "notes": "Union engagement, training"}}
  ],
  "total_duration_weeks": 16,
  "delivery_summary": "2-3 sentence narrative"
}}
"""


def delivery_agent(state: PlannerState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Generate MVP sprint plan after architecture is chosen.
    """
    print("[Delivery Agent] Building MVP sprint plan...")

    arch_options = state.get("architecture_options", [])
    chosen_id = state.get("chosen_architecture_id", "OPT-A")
    chosen = next((o for o in arch_options if o.get("id") == chosen_id),
                  arch_options[0] if arch_options else {})

    user_stories = state.get("user_stories", [])
    must_haves = [s for s in user_stories if s.get("priority") == "must-have"]
    nfrs = state.get("non_functional_requirements", [])
    blocking = state.get("blocking_unknowns", [])
    data_risks = state.get("data_risks", [])

    must_have_text = "\n".join(
        f"- {s.get('id', '?')}: {s.get('story', '')[:100]} ({s.get('story_points', '?')} pts)"
        for s in must_haves
    )

    try:
        response = llm.invoke([
            SystemMessage(content="You are a delivery lead for government AI engagements."),
            HumanMessage(content=DELIVERY_PROMPT.format(
                architecture_name=chosen.get("name", "Chosen architecture"),
                time_to_mvp_weeks=chosen.get("time_to_mvp_weeks", 16),
                must_have_stories=must_have_text or "No stories defined",
                blocking_unknowns="\n".join(f"- {b}" for b in blocking),
                data_risks="\n".join(f"- {r}" for r in data_risks[:3]),
                key_nfrs="\n".join(f"- {r}" for r in nfrs[:4]),
            )),
        ])
        content = response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)
        data = json.loads(content)

    except Exception as e:
        print(f"[Delivery Agent] LLM error: {e}")
        data = _default_delivery(chosen)

    sprint_count = len(data.get("sprint_plan", []))
    total_weeks = data.get("total_duration_weeks", chosen.get("time_to_mvp_weeks", 16))

    print(f"[Delivery Agent] {sprint_count} sprints | {total_weeks} weeks | "
          f"MVP scope: {len(data.get('mvp_scope', []))} items | "
          f"Phase 2 backlog: {len(data.get('phase2_backlog', []))} items")

    return {
        "sprint_plan": data.get("sprint_plan", []),
        "mvp_scope": data.get("mvp_scope", []),
        "phase2_backlog": data.get("phase2_backlog", []),
        "team_composition": data.get("team_composition", []),
        "total_duration_weeks": total_weeks,
        "delivery_summary": data.get("delivery_summary", ""),
        "current_node": "delivery_agent",
    }


def _default_delivery(chosen: dict) -> dict:
    weeks = chosen.get("time_to_mvp_weeks", 16)
    return {
        "sprint_plan": [
            {"sprint_number": 0, "weeks": "Weeks 1-2", "theme": "Foundation & Risk Validation",
             "goals": ["Validate BEACON API", "Confirm ATO path", "Azure environment setup", "Union engagement"],
             "deliverables": ["Environment provisioned", "BEACON API timeline confirmed", "Project charter signed"],
             "dependencies": [], "user_stories": []},
            {"sprint_number": 1, "weeks": "Weeks 3-6", "theme": "Core RAG & Policy Q&A",
             "goals": ["Ingest policy documents into Azure AI Search", "Build Q&A API with citations", "Basic worker UI"],
             "deliverables": ["Policy Q&A working in staging", "Citation links functional", "Audit logging enabled"],
             "dependencies": ["Azure environment ready", "Policy PDFs provided by agency"],
             "user_stories": ["US-01", "US-04"]},
            {"sprint_number": 2, "weeks": "Weeks 7-10", "theme": "Case Integration",
             "goals": ["BEACON integration (or CSV fallback)", "Case summarization", "Eligibility pre-check"],
             "deliverables": ["Case data flowing into AI system", "Case summary feature working", "Eligibility check MVP"],
             "dependencies": ["BEACON API available or CSV export process defined"],
             "user_stories": ["US-02", "US-03"]},
            {"sprint_number": 3, "weeks": "Weeks 11-14", "theme": "Hardening & UAT",
             "goals": ["Performance testing", "User acceptance testing with 10 workers", "ATO documentation"],
             "deliverables": ["P95 latency < 3s confirmed", "UAT sign-off", "ATO package submitted"],
             "dependencies": ["All must-have stories complete"], "user_stories": []},
            {"sprint_number": 4, "weeks": f"Weeks 15-{weeks}", "theme": "Go-Live & Stabilization",
             "goals": ["Phased rollout to 50 workers", "Training delivery", "Monitor and tune"],
             "deliverables": ["Production deployed", "Training complete", "30-day hypercare plan"],
             "dependencies": ["ATO approved or interim ATO granted"], "user_stories": []},
        ],
        "mvp_scope": ["Policy Q&A with citations (US-01)", "Case summarization (US-02)",
                      "Eligibility pre-check (US-03)", "Audit trail (US-04)"],
        "phase2_backlog": ["Similar case suggestions", "Mobile interface", "Supervisor analytics dashboard",
                           "Automated policy refresh pipeline", "Multi-language support"],
        "team_composition": [
            {"role": "AI/ML Engineer", "allocation": "1.0 FTE", "duration": f"{weeks} weeks"},
            {"role": "Backend Engineer", "allocation": "1.0 FTE", "duration": f"{weeks} weeks"},
            {"role": "Frontend Engineer", "allocation": "0.5 FTE", "duration": f"{weeks - 4} weeks"},
            {"role": "Product Manager", "allocation": "0.5 FTE", "duration": f"{weeks} weeks"},
            {"role": "Change Management Lead", "allocation": "0.5 FTE", "duration": f"{weeks - 2} weeks"},
        ],
        "total_duration_weeks": weeks,
        "delivery_summary": f"MVP deliverable in {weeks} weeks via {chosen.get('name', 'chosen architecture')}. "
                            "Sprint 0 critical for validating BEACON API and ATO path before committing to timeline.",
    }

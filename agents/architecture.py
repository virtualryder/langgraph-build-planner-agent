"""
Architecture Agent — proposes 2-3 architecture options with explicit tradeoffs.

This is the differentiating node. Instead of "here's an architecture,"
the agent produces options with cost ranges, timelines, risks, and a recommendation.
The human picks one — that choice drives the sprint plan.

Options always consider the customer's constraints:
  - FedRAMP/compliance posture
  - Existing cloud/vendor agreements
  - Budget range
  - Build vs. buy appetite
  - Timeline pressure
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import PlannerState, ArchitectureOption


ARCHITECTURE_PROMPT = """You are a principal AI solutions architect proposing architecture options
for a state government agency AI engagement.

CUSTOMER PROFILE:
Agency: {agency_name}
Budget: {budget_range}
Timeline: {timeline_pressure}
Compliance: {compliance_requirements}
Cloud preference: {cloud_preference}
Existing systems: {existing_systems}
Open source appetite: {open_source_appetite}
AI maturity: {ai_maturity}

MARKET FINDINGS:
{market_context}

REQUIREMENTS SUMMARY:
Must-have user stories: {must_have_count}
Key NFRs: {key_nfrs}

Propose exactly 3 architecture options. They should represent genuinely different approaches —
not just variations on one theme. Cover the spectrum from buy-heavy to build-heavy.

For each option be specific about:
- Actual product names (not generic "cloud AI service")
- Realistic cost ranges (not "varies")
- Realistic timelines (not "fast")
- Specific compliance path (which FedRAMP products, what authorization timeline)

Return JSON array of 3 options:
[
  {{
    "id": "OPT-A",
    "name": "Azure OpenAI + Custom RAG (Recommended)",
    "summary": "Build on Azure OpenAI Service (FedRAMP High) with a custom RAG layer over state policy docs, integrated into BEACON via API",
    "components": [
      "Azure OpenAI Service (GPT-4o, FedRAMP High)",
      "Azure AI Search (vector search, FedRAMP High)",
      "Azure Government Cloud (data residency)",
      "FastAPI backend",
      "React frontend",
      "Azure AD SSO integration"
    ],
    "build_vs_buy": "balanced",
    "time_to_mvp_weeks": 16,
    "cost_range_annual": "$180K-$280K/year",
    "compliance_posture": "Leverages existing FedRAMP High authorizations. State ATO inherited from Azure Government. Fastest path to compliance.",
    "strengths": [
      "FedRAMP High already authorized — fastest compliance path",
      "Azure enterprise agreement likely already in place",
      "Full data residency in Azure Government US regions",
      "GPT-4o performance with enterprise SLAs"
    ],
    "weaknesses": [
      "Azure OpenAI cost at scale ($0.03/1K tokens for GPT-4o)",
      "Vendor lock-in to Microsoft stack",
      "Custom RAG layer requires ML engineering resources"
    ],
    "risk_level": "medium",
    "recommended": true
  }}
]
"""


def architecture_agent(state: PlannerState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Generate 3 architecture options with tradeoffs.
    """
    print("[Architecture Agent] Generating architecture options...")

    profile = state.get("customer_profile", {})
    user_stories = state.get("user_stories", [])
    nfrs = state.get("non_functional_requirements", [])
    market_context = state.get("competitive_landscape", "")[:600]

    must_have_count = sum(1 for s in user_stories if s.get("priority") == "must-have")

    try:
        response = llm.invoke([
            SystemMessage(content="You are a principal AI solutions architect for government engagements."),
            HumanMessage(content=ARCHITECTURE_PROMPT.format(
                agency_name=profile.get("agency_name", "State Agency"),
                budget_range=profile.get("budget_range", "Unknown"),
                timeline_pressure=profile.get("timeline_pressure", "Unknown"),
                compliance_requirements=", ".join(profile.get("compliance_requirements", [])),
                cloud_preference=profile.get("cloud_preference", "No preference"),
                existing_systems=", ".join(profile.get("existing_systems", [])),
                open_source_appetite=profile.get("open_source_appetite", "mixed"),
                ai_maturity=profile.get("ai_maturity", "exploring"),
                market_context=market_context,
                must_have_count=must_have_count,
                key_nfrs="\n".join(f"- {r}" for r in nfrs[:5]),
            )),
        ])
        content = response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)
        options: list[ArchitectureOption] = json.loads(content)

    except Exception as e:
        print(f"[Architecture Agent] LLM error: {e}")
        options = _default_options()

    recommended = next((o for o in options if o.get("recommended")), options[0] if options else {})

    architecture_summary = (
        f"Generated {len(options)} architecture options. "
        f"Recommended: {recommended.get('name', 'Unknown')} — "
        f"{recommended.get('time_to_mvp_weeks', '?')} weeks to MVP, "
        f"{recommended.get('cost_range_annual', 'unknown cost')}."
    )

    print(f"[Architecture Agent] {len(options)} options | "
          f"Recommended: {recommended.get('name', 'Unknown')}")

    return {
        "architecture_options": options,
        "architecture_summary": architecture_summary,
        "current_node": "architecture_agent",
    }


def _default_options() -> list[ArchitectureOption]:
    return [
        {
            "id": "OPT-A",
            "name": "Azure OpenAI + Custom RAG (Recommended)",
            "summary": "Build on Azure OpenAI Service (FedRAMP High) with a custom RAG layer over state policy documents, integrated into BEACON via REST API",
            "components": ["Azure OpenAI Service (GPT-4o)", "Azure AI Search", "Azure Government Cloud", "FastAPI", "React", "Azure AD SSO"],
            "build_vs_buy": "balanced",
            "time_to_mvp_weeks": 16,
            "cost_range_annual": "$180K-$280K/year",
            "compliance_posture": "FedRAMP High authorized. State ATO inheritable from Azure Government. Fastest compliance path.",
            "strengths": ["FedRAMP High already authorized", "Full data residency", "Enterprise SLAs", "Strong Azure ecosystem"],
            "weaknesses": ["Token costs at scale", "Microsoft vendor lock-in", "Requires ML engineering"],
            "risk_level": "medium",
            "recommended": True,
        },
        {
            "id": "OPT-B",
            "name": "Verint Government AI (Buy-Heavy)",
            "summary": "Deploy Verint's FedRAMP Moderate authorized AI platform with pre-built integrations for government case management",
            "components": ["Verint Government AI Platform", "Verint Knowledge Hub", "Pre-built SNAP/Medicaid connectors", "Verint Analytics"],
            "build_vs_buy": "mostly-buy",
            "time_to_mvp_weeks": 10,
            "cost_range_annual": "$250K-$400K/year",
            "compliance_posture": "FedRAMP Moderate authorized. Fastest deployment path. Less customization flexibility.",
            "strengths": ["Fastest time to deployment", "Pre-built government connectors", "Vendor handles infrastructure"],
            "weaknesses": ["Higher annual cost", "Limited customization", "Vendor dependency for updates"],
            "risk_level": "low",
            "recommended": False,
        },
        {
            "id": "OPT-C",
            "name": "Open Source Stack (Build-Heavy)",
            "summary": "Build on Llama 3 + LangChain + pgvector deployed in state-managed infrastructure for maximum control and lowest long-term cost",
            "components": ["Llama 3 70B (self-hosted)", "LangChain + LangGraph", "pgvector on AWS GovCloud", "FastAPI", "React"],
            "build_vs_buy": "mostly-build",
            "time_to_mvp_weeks": 28,
            "cost_range_annual": "$80K-$140K/year",
            "compliance_posture": "Requires full ATO process (12-18 months). Not recommended given timeline pressure.",
            "strengths": ["Lowest long-term cost", "No vendor lock-in", "Full data control", "Customizable"],
            "weaknesses": ["Longest path to compliance", "Requires ML infrastructure team", "Highest build risk"],
            "risk_level": "high",
            "recommended": False,
        },
    ]

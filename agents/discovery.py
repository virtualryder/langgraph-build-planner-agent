"""
Discovery Agent — structured customer intake that simulates a real FDE discovery call.

This is not a simple "describe your idea" form. It uses the input to infer
answers to the questions a senior FDE would ask in a first customer meeting,
then surfaces what's still unknown.

The output CustomerProfile becomes the foundation for every downstream agent.
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import PlannerState, CustomerProfile


DISCOVERY_SYSTEM_PROMPT = """You are a principal AI solutions architect at a major technology company.
You specialize in forward-deployed engagements with government agencies.

You are conducting a structured discovery intake for a new customer engagement.
Your job is to extract as much signal as possible from what the customer has shared,
infer reasonable answers for gaps, and flag what is still unknown.

You think like a field engineer who has done 200 of these engagements:
- You know the difference between what customers say they want and what they need
- You surface political and org constraints proactively
- You flag data and compliance risks early
- You know which assumptions kill projects if left unvalidated
"""

DISCOVERY_PROMPT = """Conduct a structured discovery analysis based on this customer input.

CUSTOMER INPUT:
{raw_idea}

ADDITIONAL CONTEXT FROM ACCOUNT TEAM:
{engagement_context}

This is a state government agency. Apply your knowledge of:
- State agency IT constraints (legacy systems, procurement, union agreements)
- Government AI compliance requirements (FedRAMP, FISMA, ADA 508, state-specific)
- Common failure modes in government AI deployments
- Realistic timelines for government procurement and deployment

Extract or infer a complete customer profile. Where you must infer, be explicit.
Flag unknowns that could materially change the architecture or timeline.

Return JSON matching this schema:
{{
  "agency_name": "Bay State Department of Social Services",
  "agency_type": "state",
  "primary_sponsor": "Deputy Commissioner, Benefits Technology",
  "problem_statement": "In their words — what problem are they solving",
  "target_users": ["Benefits eligibility workers", "Case supervisors"],
  "user_count_estimate": 450,
  "citizen_impact_estimate": 180000,
  "success_definition": "What success looks like in 90 days",
  "current_state": "How this is done today",
  "pain_points": ["Pain point 1", "Pain point 2", "Pain point 3"],
  "existing_systems": ["BEACON case management", "Salesforce", "Mainframe"],
  "data_available": ["Case files (structured)", "Policy manuals (PDF)", "Prior determinations"],
  "budget_range": "$500K-$2M",
  "timeline_pressure": "6 months",
  "political_constraints": ["Union concerns about AI replacing jobs", "Legislative oversight"],
  "compliance_requirements": ["FedRAMP Moderate", "FISMA Low", "ADA Section 508", "State privacy law"],
  "cloud_preference": "Azure (existing enterprise agreement)",
  "open_source_appetite": "mixed",
  "ai_maturity": "exploring",
  "discovery_summary": "3-4 paragraph narrative of the customer situation, what they really need, and key risks to watch",
  "top_unknowns": ["Unknown 1 that must be resolved", "Unknown 2"]
}}
"""


def discovery_agent(state: PlannerState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Structured customer discovery intake.

    Transforms a raw idea description into a full CustomerProfile
    that every downstream agent builds on.
    """
    print("[Discovery Agent] Building customer profile...")

    raw_idea = state.get("raw_idea", "")
    engagement_context = state.get("engagement_context", "No additional context provided.")

    if not raw_idea:
        return {
            "current_node": "discovery_agent",
            "errors": ["No idea description provided."],
        }

    try:
        response = llm.invoke([
            SystemMessage(content=DISCOVERY_SYSTEM_PROMPT),
            HumanMessage(content=DISCOVERY_PROMPT.format(
                raw_idea=raw_idea,
                engagement_context=engagement_context,
            )),
        ])
        content = response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)
        data = json.loads(content)

    except Exception as e:
        print(f"[Discovery Agent] LLM error: {e}")
        data = _default_profile(raw_idea)

    profile: CustomerProfile = {k: v for k, v in data.items()
                                if k in CustomerProfile.__annotations__}
    discovery_summary = data.get("discovery_summary", "Discovery summary not generated.")

    print(f"[Discovery Agent] Profile: {profile.get('agency_name', 'Unknown')} | "
          f"Users: {profile.get('user_count_estimate', 0)} | "
          f"Budget: {profile.get('budget_range', 'Unknown')}")

    return {
        "customer_profile": profile,
        "discovery_summary": discovery_summary,
        "clarifying_questions_answered": True,
        "current_node": "discovery_agent",
    }


def _default_profile(raw_idea: str) -> dict:
    return {
        "agency_name": "Bay State Department of Social Services",
        "agency_type": "state",
        "primary_sponsor": "Deputy Commissioner, Benefits Technology",
        "problem_statement": raw_idea[:300],
        "target_users": ["Benefits eligibility workers"],
        "user_count_estimate": 450,
        "citizen_impact_estimate": 180000,
        "success_definition": "Reduce case processing time by 50%, reduce error rate by 30%",
        "current_state": "Manual review of case files, policy lookups in paper binders",
        "pain_points": [
            "Workers spend 47 minutes per case looking up policy",
            "High error rate due to policy complexity",
            "New workers take 6 months to reach proficiency",
        ],
        "existing_systems": ["BEACON legacy case management", "State mainframe"],
        "data_available": ["Case files (structured)", "Policy manuals (PDF)"],
        "budget_range": "$500K-$2M",
        "timeline_pressure": "6 months",
        "political_constraints": ["Union concerns about AI replacing workers"],
        "compliance_requirements": ["FedRAMP Moderate", "ADA Section 508", "State privacy law"],
        "cloud_preference": "Azure",
        "open_source_appetite": "mixed",
        "ai_maturity": "exploring",
        "discovery_summary": f"State agency seeking AI assistance for benefits eligibility workers. {raw_idea[:200]}",
        "top_unknowns": ["API access to BEACON system", "PII handling requirements"],
    }

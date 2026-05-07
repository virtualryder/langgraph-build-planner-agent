"""
Risk & Assumption Agent — explicit assumption register with confidence scores.

Every PRD is full of hidden assumptions. This agent makes them explicit.
Low-confidence assumptions become blocking items in the sprint plan.

This is what separates experienced FDE delivery from junior consulting:
surface the risks NOW, not in sprint 3 when it's too late.
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import PlannerState, Assumption, Risk


RISK_PROMPT = """You are a principal delivery architect with 15 years of government AI project experience.
You have seen projects fail. Your job is to surface the risks and assumptions NOW,
before the customer commits to a timeline or budget.

CUSTOMER: {agency_name}
PROBLEM: {problem_statement}
CHOSEN ARCHITECTURE: {architecture_name}
DATA RISKS IDENTIFIED: {data_risks}
POLITICAL CONSTRAINTS: {political_constraints}
COMPLIANCE REQUIREMENTS: {compliance_requirements}
TIMELINE: {timeline_pressure}
AI MATURITY: {ai_maturity}

Generate:
1. An assumption register (10-12 assumptions) with confidence scores
2. A risk register (8-10 risks) with likelihood, impact, and mitigation

For assumptions: be ruthless. Surface the ones that kill projects:
- "We assume the BEACON API can be built in 4 weeks" (it never can)
- "We assume union leadership will support this" (validate early)
- "We assume data quality is sufficient" (it never is)

For risks: include at least one political risk, one data risk,
one compliance risk, one adoption/change management risk.

Return JSON:
{{
  "assumptions": [
    {{
      "id": "ASM-01",
      "assumption": "BEACON case management system has or can expose a documented REST API within 8 weeks",
      "category": "technical",
      "confidence": "low",
      "if_wrong_impact": "MVP delayed by 3-6 months. May require screen scraping or manual data export as workaround.",
      "validation_action": "Sprint 0: Agency IT confirms API roadmap and assigns developer resource",
      "blocks_sprint": 1
    }}
  ],
  "risks": [
    {{
      "id": "RISK-01",
      "risk": "BEACON API development takes longer than 8 weeks",
      "category": "technical",
      "likelihood": "high",
      "impact": "high",
      "mitigation": "Begin BEACON API development in week 1. Design AI system to work with CSV exports as interim fallback.",
      "owner": "Agency IT Director",
      "early_warning_sign": "Agency IT has not assigned a developer to BEACON API by end of week 2"
    }}
  ],
  "blocking_unknowns": [
    "BEACON API availability and timeline",
    "Union engagement plan and leadership support",
    "FedRAMP ATO inheritance process and timeline with state CISO"
  ]
}}
"""


def risk_agent(state: PlannerState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Generate assumption register and risk register.
    """
    print("[Risk Agent] Building assumption and risk registers...")

    profile = state.get("customer_profile", {})
    arch_options = state.get("architecture_options", [])
    chosen_id = state.get("chosen_architecture_id", "OPT-A")
    chosen = next((o for o in arch_options if o.get("id") == chosen_id),
                  arch_options[0] if arch_options else {})
    data_risks = state.get("data_risks", [])

    try:
        response = llm.invoke([
            SystemMessage(content="You are a principal delivery architect who surfaces risks early."),
            HumanMessage(content=RISK_PROMPT.format(
                agency_name=profile.get("agency_name", "State Agency"),
                problem_statement=profile.get("problem_statement", "")[:300],
                architecture_name=chosen.get("name", "Chosen architecture"),
                data_risks="\n".join(f"- {r}" for r in data_risks[:5]),
                political_constraints="\n".join(f"- {c}" for c in profile.get("political_constraints", [])),
                compliance_requirements=", ".join(profile.get("compliance_requirements", [])),
                timeline_pressure=profile.get("timeline_pressure", "Unknown"),
                ai_maturity=profile.get("ai_maturity", "Unknown"),
            )),
        ])
        content = response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)
        data = json.loads(content)

    except Exception as e:
        print(f"[Risk Agent] LLM error: {e}")
        data = _default_risks()

    assumptions = data.get("assumptions", [])
    risks = data.get("risks", [])
    blocking = data.get("blocking_unknowns", [])

    high_risks = [r for r in risks if r.get("likelihood") == "high" and r.get("impact") == "high"]
    low_confidence = [a for a in assumptions if a.get("confidence") in ("low", "unknown")]

    risk_summary = (
        f"{len(risks)} risks identified ({len(high_risks)} high/high). "
        f"{len(assumptions)} assumptions surfaced ({len(low_confidence)} low-confidence). "
        f"{len(blocking)} blocking unknowns must be resolved before sprint 1."
    )

    print(f"[Risk Agent] {len(risks)} risks | {len(assumptions)} assumptions | {len(blocking)} blockers")

    return {
        "assumptions": assumptions,
        "risks": risks,
        "blocking_unknowns": blocking,
        "risk_summary": risk_summary,
        "current_node": "risk_agent",
    }


def _default_risks() -> dict:
    return {
        "assumptions": [
            {"id": "ASM-01", "assumption": "BEACON has or can expose a REST API within 8 weeks", "category": "technical", "confidence": "low", "if_wrong_impact": "MVP delayed 3-6 months", "validation_action": "Sprint 0: confirm with Agency IT", "blocks_sprint": 1},
            {"id": "ASM-02", "assumption": "Union leadership will support AI assistant deployment", "category": "organizational", "confidence": "unknown", "if_wrong_impact": "Workers boycott the tool — 0% adoption", "validation_action": "Engage union rep in week 1 discovery", "blocks_sprint": None},
            {"id": "ASM-03", "assumption": "Azure Government FedRAMP ATO can be inherited by state in < 3 months", "category": "regulatory", "confidence": "medium", "if_wrong_impact": "Production launch delayed pending state CISO review", "validation_action": "State CISO to confirm inheritance path in sprint 0", "blocks_sprint": 4},
            {"id": "ASM-04", "assumption": "Policy documents are in digital/PDF format and current", "category": "data", "confidence": "medium", "if_wrong_impact": "RAG quality degraded, manual digitization required", "validation_action": "Audit 3 policy manuals in week 1", "blocks_sprint": 1},
            {"id": "ASM-05", "assumption": "Workers will adopt the tool without significant change management", "category": "organizational", "confidence": "low", "if_wrong_impact": "Low adoption despite functional system", "validation_action": "Include 2-3 eligibility workers in co-design from day 1", "blocks_sprint": None},
        ],
        "risks": [
            {"id": "RISK-01", "risk": "BEACON API development delayed beyond 8 weeks", "category": "technical", "likelihood": "high", "impact": "high", "mitigation": "Design for CSV export fallback from day 1. Start BEACON API in parallel.", "owner": "Agency IT Director", "early_warning_sign": "No developer assigned to BEACON API by end of week 2"},
            {"id": "RISK-02", "risk": "Union resistance leads to worker boycott of AI tool", "category": "organizational", "likelihood": "medium", "impact": "high", "mitigation": "Engage union leadership in week 1. Position as assistance, not replacement. Co-design with workers.", "owner": "Agency Deputy Commissioner", "early_warning_sign": "Union requests meeting to discuss concerns"},
            {"id": "RISK-03", "risk": "AI generates incorrect policy answers leading to wrong determinations", "category": "technical", "likelihood": "medium", "impact": "high", "mitigation": "Implement confidence thresholds. Human must confirm all determinations. Audit trail for all AI recommendations.", "owner": "Product team", "early_warning_sign": "QA testing shows > 5% incorrect policy answers"},
            {"id": "RISK-04", "risk": "FedRAMP ATO process takes longer than anticipated", "category": "regulatory", "likelihood": "medium", "impact": "medium", "mitigation": "Use Azure OpenAI Government (already FedRAMP High). Work with state CISO from day 1 on inheritance process.", "owner": "State CISO", "early_warning_sign": "CISO requests full ATO rather than inheritance"},
            {"id": "RISK-05", "risk": "Policy documents are not kept current in knowledge base", "category": "data", "likelihood": "high", "impact": "medium", "mitigation": "Build automated ingestion pipeline with staleness alerts. Assign policy team owner for knowledge base.", "owner": "Policy Division", "early_warning_sign": "Policy update not reflected in system within 48 hours"},
        ],
        "blocking_unknowns": [
            "BEACON API availability — must confirm before sprint 1",
            "Union engagement plan and leadership buy-in",
            "State CISO FedRAMP inheritance process and timeline",
        ],
    }

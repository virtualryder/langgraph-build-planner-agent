"""
Requirements Agent — user stories, success metrics, and non-functional requirements.

Produces a structured requirements set that maps directly to the sprint plan.
Every user story has an acceptance criterion and a priority classification.
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import PlannerState, UserStory


REQUIREMENTS_PROMPT = """You are a senior product manager and AI solutions architect.
Write user stories for an AI assistant that helps government benefits eligibility workers.

CUSTOMER PROFILE:
Agency: {agency_name}
Target users: {target_users}
Pain points: {pain_points}
Success definition: {success_definition}
Compliance requirements: {compliance_requirements}

MARKET CONTEXT:
{market_context}

Write 10-14 user stories across these personas:
- Benefits eligibility worker (primary)
- Case supervisor
- IT administrator
- Compliance officer (for audit trail stories)

For each story: include 2-3 acceptance criteria and assign priority and story points (1, 2, 3, 5, 8).

Also provide:
- 5-6 measurable success metrics with baselines and targets
- 8-10 non-functional requirements (performance, security, accessibility, compliance)

Return JSON:
{{
  "user_stories": [
    {{
      "id": "US-01",
      "persona": "Benefits eligibility worker",
      "story": "As a benefits eligibility worker, I want to ask policy questions in plain language so that I can get accurate answers without manually searching the 400-page policy manual.",
      "acceptance_criteria": [
        "Response returned in < 3 seconds",
        "Every answer includes a citation to the source policy section",
        "Worker can click the citation to view the source document"
      ],
      "priority": "must-have",
      "sprint": 1,
      "story_points": 8
    }}
  ],
  "success_metrics": [
    {{
      "metric": "Case processing time",
      "baseline": "47 minutes average",
      "target": "< 20 minutes",
      "measurement_method": "BEACON system timestamps"
    }}
  ],
  "non_functional_requirements": [
    "System must achieve FedRAMP Moderate authorization before production deployment",
    "All PII data must remain within state Azure Government tenant — no data leaves the boundary",
    "Response time P95 < 3 seconds for policy Q&A queries",
    "System must comply with ADA Section 508 for accessibility",
    "All queries and responses must be logged for audit with 7-year retention"
  ]
}}
"""


def requirements_agent(state: PlannerState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Generate structured user stories, success metrics, and NFRs.
    """
    print("[Requirements Agent] Writing user stories and success metrics...")

    profile = state.get("customer_profile", {})
    market_context = state.get("competitive_landscape", "No market research available.")[:500]

    try:
        response = llm.invoke([
            SystemMessage(content="You are a senior product manager for a government AI engagement."),
            HumanMessage(content=REQUIREMENTS_PROMPT.format(
                agency_name=profile.get("agency_name", "State Agency"),
                target_users=", ".join(profile.get("target_users", ["Eligibility workers"])),
                pain_points="\n".join(f"- {p}" for p in profile.get("pain_points", [])),
                success_definition=profile.get("success_definition", ""),
                compliance_requirements=", ".join(profile.get("compliance_requirements", [])),
                market_context=market_context,
            )),
        ])
        content = response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)
        data = json.loads(content)

    except Exception as e:
        print(f"[Requirements Agent] LLM error: {e}")
        data = _default_requirements()

    user_stories = data.get("user_stories", [])
    must_haves = sum(1 for s in user_stories if s.get("priority") == "must-have")
    total_points = sum(s.get("story_points", 0) for s in user_stories if s.get("priority") == "must-have")

    print(f"[Requirements Agent] {len(user_stories)} stories | "
          f"{must_haves} must-haves | {total_points} MVP story points")

    return {
        "user_stories": user_stories,
        "success_metrics": data.get("success_metrics", []),
        "non_functional_requirements": data.get("non_functional_requirements", []),
        "current_node": "requirements_agent",
    }


def _default_requirements() -> dict:
    return {
        "user_stories": [
            {
                "id": "US-01",
                "persona": "Benefits eligibility worker",
                "story": "As a benefits eligibility worker, I want to ask policy questions in plain language so that I can get accurate answers without manually searching the 400-page policy manual.",
                "acceptance_criteria": [
                    "Response returned in < 3 seconds",
                    "Every answer cites the source policy section with a link",
                    "Worker can flag an answer as incorrect for supervisor review",
                ],
                "priority": "must-have",
                "sprint": 1,
                "story_points": 8,
            },
            {
                "id": "US-02",
                "persona": "Benefits eligibility worker",
                "story": "As a benefits eligibility worker, I want the AI to summarize a case file so that I can understand the key facts in 2 minutes instead of 20.",
                "acceptance_criteria": [
                    "Summary includes: applicant demographics, program applied for, income/asset data, household composition",
                    "Summary flags missing required documents",
                    "Worker can expand any summary item to see source data",
                ],
                "priority": "must-have",
                "sprint": 2,
                "story_points": 5,
            },
            {
                "id": "US-03",
                "persona": "Benefits eligibility worker",
                "story": "As a benefits eligibility worker, I want the AI to check a case against eligibility rules so that I can catch potential errors before submitting a determination.",
                "acceptance_criteria": [
                    "Checks all applicable rules for the program(s) applied for",
                    "Flags any potential eligibility issues with citation to the rule",
                    "Final determination is always made by the human worker, not the AI",
                ],
                "priority": "must-have",
                "sprint": 2,
                "story_points": 8,
            },
            {
                "id": "US-04",
                "persona": "Case supervisor",
                "story": "As a case supervisor, I want to see an audit log of all AI interactions for a case so that I can review AI recommendations during QA.",
                "acceptance_criteria": [
                    "Audit log is immutable and searchable",
                    "Log shows query, response, citations used, and worker action taken",
                    "Exportable to PDF for case file documentation",
                ],
                "priority": "must-have",
                "sprint": 1,
                "story_points": 5,
            },
            {
                "id": "US-05",
                "persona": "Benefits eligibility worker",
                "story": "As a benefits eligibility worker, I want the AI to suggest similar past cases so that I can see how analogous situations were handled.",
                "acceptance_criteria": [
                    "Shows top 3 similar cases with outcome and reasoning",
                    "PII is redacted in similar case display",
                    "Similar cases are from the same program and state",
                ],
                "priority": "should-have",
                "sprint": 3,
                "story_points": 8,
            },
        ],
        "success_metrics": [
            {"metric": "Case processing time", "baseline": "47 minutes", "target": "< 20 minutes", "measurement_method": "BEACON timestamps"},
            {"metric": "Error rate (determination errors)", "baseline": "8.3%", "target": "< 3%", "measurement_method": "QA audit samples"},
            {"metric": "New worker time-to-proficiency", "baseline": "6 months", "target": "< 6 weeks", "measurement_method": "HR training records"},
            {"metric": "Worker satisfaction score", "baseline": "Not measured", "target": "> 4.0/5.0", "measurement_method": "Quarterly survey"},
        ],
        "non_functional_requirements": [
            "FedRAMP Moderate authorization required before production deployment",
            "All PII data must remain within state Azure Government tenant",
            "Response time P95 < 3 seconds",
            "ADA Section 508 compliance required",
            "All AI interactions logged with 7-year retention",
            "System must degrade gracefully if AI service is unavailable (fallback to static policy search)",
            "Must integrate with existing BEACON SSO (SAML 2.0)",
        ],
    }

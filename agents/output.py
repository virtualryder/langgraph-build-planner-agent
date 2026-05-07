"""
Output Agent — assemble the complete engagement package.

Takes all upstream state and produces:
1. Executive Brief (1-page sponsor summary)
2. Full PRD with user stories and acceptance criteria
3. Architecture Decision Record (ADR) for the chosen option
4. Sprint Plan document
5. Risk & Assumption Register
6. Combined final package in Markdown + styled HTML

This is the artifact the delivery team walks into the first stakeholder meeting with.
"""

import re
from datetime import date
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import PlannerState


EXECUTIVE_BRIEF_PROMPT = """You are a principal AI solutions architect presenting to a government agency sponsor.
Write a 1-page executive brief for their AI initiative.

AGENCY: {agency_name}
PROBLEM: {problem_statement}
CHOSEN ARCHITECTURE: {architecture_name}
COST: {cost_range}
TIMELINE: {timeline} weeks to MVP
MUST-HAVE USER STORIES: {must_have_count} stories
DELIVERY SUMMARY: {delivery_summary}
RISK SUMMARY: {risk_summary}
TOP RISKS: {top_risks}

Write a concise executive brief (300-400 words) in this structure:
1. The Problem (2-3 sentences — in plain language, no jargon)
2. The Solution (what we're building and why this approach)
3. What You Get at MVP (3-4 bullet points — outcomes, not features)
4. Timeline & Investment (brief, direct)
5. What We Need From You (3-4 bullets — decisions and resources required from the agency)
6. Top Risks (2-3 — be direct, not diplomatic)

Write for a Deputy Commissioner, not a CTO. Plain language. No acronyms without definition.
Return plain text (no JSON, no code blocks).
"""


def output_agent(state: PlannerState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Assemble the complete engagement artifact package.
    """
    print("[Output Agent] Assembling final engagement package...")

    profile = state.get("customer_profile", {})
    arch_options = state.get("architecture_options", [])
    chosen_id = state.get("chosen_architecture_id", "OPT-A")
    chosen = next((o for o in arch_options if o.get("id") == chosen_id),
                  arch_options[0] if arch_options else {})

    user_stories = state.get("user_stories", [])
    must_haves = [s for s in user_stories if s.get("priority") == "must-have"]
    risks = state.get("risks", [])
    high_risks = [r for r in risks if r.get("likelihood") == "high" and r.get("impact") == "high"]

    # --- Executive Brief (LLM) ---
    try:
        response = llm.invoke([
            SystemMessage(content="You are a principal AI solutions architect."),
            HumanMessage(content=EXECUTIVE_BRIEF_PROMPT.format(
                agency_name=profile.get("agency_name", "State Agency"),
                problem_statement=profile.get("problem_statement", "")[:300],
                architecture_name=chosen.get("name", "Chosen architecture"),
                cost_range=chosen.get("cost_range_annual", "TBD"),
                timeline=chosen.get("time_to_mvp_weeks", 16),
                must_have_count=len(must_haves),
                delivery_summary=state.get("delivery_summary", ""),
                risk_summary=state.get("risk_summary", ""),
                top_risks="\n".join(f"- {r.get('risk', '')}" for r in high_risks[:3]),
            )),
        ])
        executive_brief = response.content.strip()
    except Exception as e:
        print(f"[Output Agent] Executive brief LLM error: {e}")
        executive_brief = _default_executive_brief(profile, chosen, state)

    # --- Assemble all artifacts ---
    prd_markdown = _build_prd(state, profile, chosen)
    adr_markdown = _build_adr(chosen, profile)
    sprint_markdown = _build_sprint_plan(state, chosen)
    risk_markdown = _build_risk_register(state)

    full_markdown = _assemble_full_package(
        profile, chosen, executive_brief,
        prd_markdown, adr_markdown, sprint_markdown, risk_markdown, state,
    )
    full_html = _wrap_html(full_markdown, profile.get("agency_name", "State Agency"))

    artifact_summary = (
        f"Engagement package assembled for {profile.get('agency_name', 'State Agency')}. "
        f"Architecture: {chosen.get('name', 'Chosen')} | "
        f"{len(user_stories)} user stories | "
        f"{len(state.get('sprint_plan', []))} sprints | "
        f"{len(state.get('risks', []))} risks documented."
    )

    print(f"[Output Agent] Package ready — {len(full_markdown)} chars of Markdown")

    return {
        "executive_brief": executive_brief,
        "prd_document": prd_markdown,
        "adr_document": adr_markdown,
        "sprint_plan_document": sprint_markdown,
        "full_package_markdown": full_markdown,
        "full_package_html": full_html,
        "artifact_summary": artifact_summary,
        "current_node": "output_agent",
    }


# ─── Document builders ────────────────────────────────────────────────────────

def _build_prd(state: PlannerState, profile: dict, chosen: dict) -> str:
    agency = profile.get("agency_name", "State Agency")
    today = date.today().strftime("%B %d, %Y")
    user_stories = state.get("user_stories", [])
    success_metrics = state.get("success_metrics", [])
    nfrs = state.get("non_functional_requirements", [])
    data_sources = state.get("data_sources", [])

    lines = [
        f"# Product Requirements Document",
        f"**{agency} — AI Benefits Assistant**  ",
        f"**Date:** {today}  ",
        f"**Architecture:** {chosen.get('name', 'TBD')}  ",
        f"**Status:** Draft — pending stakeholder review",
        "",
        "---",
        "",
        "## 1. Problem Statement",
        "",
        profile.get("problem_statement", "Not defined."),
        "",
        "## 2. Target Users",
        "",
    ]
    for u in profile.get("target_users", []):
        lines.append(f"- {u}")

    lines += ["", "## 3. Pain Points", ""]
    for p in profile.get("pain_points", []):
        lines.append(f"- {p}")

    lines += ["", "## 4. Definition of Success", ""]
    lines.append(profile.get("success_definition", "Not defined."))

    lines += ["", "## 5. Success Metrics", "", "| Metric | Baseline | Target | Measurement |", "|--------|----------|--------|-------------|"]
    for m in success_metrics:
        lines.append(f"| {m.get('metric', '')} | {m.get('baseline', '')} | {m.get('target', '')} | {m.get('measurement_method', '')} |")

    lines += ["", "## 6. User Stories", ""]
    priorities = ["must-have", "should-have", "nice-to-have"]
    for priority in priorities:
        stories = [s for s in user_stories if s.get("priority") == priority]
        if not stories:
            continue
        label = priority.upper()
        lines.append(f"### {label}")
        lines.append("")
        for s in stories:
            lines += [
                f"**{s.get('id', '?')}** — {s.get('persona', '')}  ",
                f"_{s.get('story', '')}_  ",
                f"**Points:** {s.get('story_points', '?')} | **Sprint:** {s.get('sprint', '?')}",
                "",
                "**Acceptance Criteria:**",
            ]
            for ac in s.get("acceptance_criteria", []):
                lines.append(f"- {ac}")
            lines.append("")

    lines += ["## 7. Non-Functional Requirements", ""]
    for nfr in nfrs:
        lines.append(f"- {nfr}")

    lines += ["", "## 8. Data Sources", "", "| Source | Type | PII Sensitivity | Availability |", "|--------|------|-----------------|--------------|"]
    for d in data_sources:
        lines.append(
            f"| {d.get('name', '')} | {d.get('type', '')} | {d.get('pii_sensitivity', '')} | {d.get('availability', '')} |"
        )

    lines += ["", "## 9. Out of Scope (MVP)", ""]
    for item in state.get("phase2_backlog", []):
        lines.append(f"- {item}")

    return "\n".join(lines)


def _build_adr(chosen: dict, profile: dict) -> str:
    today = date.today().strftime("%B %d, %Y")
    agency = profile.get("agency_name", "State Agency")

    lines = [
        "# Architecture Decision Record (ADR)",
        f"**{agency} AI Benefits Assistant**  ",
        f"**Date:** {today}  ",
        f"**Status:** Accepted",
        "",
        "---",
        "",
        "## Context",
        "",
        f"{agency} requires an AI assistant for benefits eligibility workers. "
        "Three architecture options were evaluated. This document records the chosen approach and rationale.",
        "",
        "## Decision",
        "",
        f"**Selected:** {chosen.get('name', 'TBD')}",
        "",
        chosen.get("summary", ""),
        "",
        "## Components",
        "",
    ]
    for c in chosen.get("components", []):
        lines.append(f"- {c}")

    lines += [
        "",
        "## Rationale",
        "",
        f"**Build vs. Buy:** {chosen.get('build_vs_buy', 'balanced')}  ",
        f"**Time to MVP:** {chosen.get('time_to_mvp_weeks', '?')} weeks  ",
        f"**Annual Cost:** {chosen.get('cost_range_annual', 'TBD')}  ",
        f"**Risk Level:** {chosen.get('risk_level', 'medium')}",
        "",
        "**Compliance Posture:**  ",
        chosen.get("compliance_posture", ""),
        "",
        "### Strengths",
        "",
    ]
    for s in chosen.get("strengths", []):
        lines.append(f"- {s}")

    lines += ["", "### Weaknesses / Tradeoffs", ""]
    for w in chosen.get("weaknesses", []):
        lines.append(f"- {w}")

    lines += [
        "",
        "## Alternatives Considered",
        "",
        "Two alternative options were evaluated and rejected:",
        "",
        "- **OPT-B (Buy-Heavy):** Higher cost, faster deployment but reduced customization flexibility",
        "- **OPT-C (Open Source Build-Heavy):** Lowest long-term cost but 12-18 month ATO path incompatible with timeline",
        "",
        "## Consequences",
        "",
        "- Azure enterprise agreement must be extended to Azure Government",
        "- ML engineering resource required for RAG pipeline",
        "- BEACON API development is critical path — must begin in Sprint 0",
        "- ATO inheritance process must begin immediately with state CISO",
    ]

    return "\n".join(lines)


def _build_sprint_plan(state: PlannerState, chosen: dict) -> str:
    sprint_plan = state.get("sprint_plan", [])
    mvp_scope = state.get("mvp_scope", [])
    phase2 = state.get("phase2_backlog", [])
    team = state.get("team_composition", [])
    total_weeks = state.get("total_duration_weeks", chosen.get("time_to_mvp_weeks", 16))

    lines = [
        "# MVP Sprint Plan",
        f"**Architecture:** {chosen.get('name', 'TBD')}  ",
        f"**Total Duration:** {total_weeks} weeks",
        "",
        "---",
        "",
        "## MVP Scope",
        "",
    ]
    for item in mvp_scope:
        lines.append(f"- {item}")

    lines += ["", "## Phase 2 Backlog (Out of Scope for MVP)", ""]
    for item in phase2:
        lines.append(f"- {item}")

    lines += ["", "---", "", "## Sprint Plan", ""]
    for sprint in sprint_plan:
        num = sprint.get("sprint_number", "?")
        label = "Sprint 0 — Foundation & Risk Validation" if num == 0 else f"Sprint {num} — {sprint.get('theme', '')}"
        lines += [
            f"### {label}",
            f"**{sprint.get('weeks', '')}**",
            "",
            "**Goals:**",
        ]
        for g in sprint.get("goals", []):
            lines.append(f"- {g}")

        lines += ["", "**Deliverables:**"]
        for d in sprint.get("deliverables", []):
            lines.append(f"- {d}")

        stories = sprint.get("user_stories", [])
        if stories:
            lines += ["", f"**User Stories:** {', '.join(stories)}"]

        deps = sprint.get("dependencies", [])
        if deps:
            lines += ["", "**Dependencies:**"]
            for dep in deps:
                lines.append(f"- {dep}")

        lines.append("")

    lines += ["---", "", "## Team Composition", "", "| Role | Allocation | Duration | Notes |", "|------|------------|----------|-------|"]
    for member in team:
        lines.append(
            f"| {member.get('role', '')} | {member.get('allocation', '')} | {member.get('duration', '')} | {member.get('notes', '')} |"
        )

    return "\n".join(lines)


def _build_risk_register(state: PlannerState) -> str:
    assumptions = state.get("assumptions", [])
    risks = state.get("risks", [])
    blocking = state.get("blocking_unknowns", [])

    lines = [
        "# Risk & Assumption Register",
        "",
        "---",
        "",
        "## Blocking Unknowns — Must Resolve in Sprint 0",
        "",
    ]
    for b in blocking:
        lines.append(f"- **{b}**")

    lines += [
        "",
        "---",
        "",
        "## Assumption Register",
        "",
        "| ID | Assumption | Category | Confidence | If Wrong | Validation Action | Blocks Sprint |",
        "|----|-----------|----------|------------|----------|-------------------|---------------|",
    ]
    for a in assumptions:
        lines.append(
            f"| {a.get('id', '')} | {a.get('assumption', '')[:60]}... | "
            f"{a.get('category', '')} | {a.get('confidence', '')} | "
            f"{a.get('if_wrong_impact', '')[:50]}... | "
            f"{a.get('validation_action', '')[:50]}... | "
            f"{a.get('blocks_sprint', 'None')} |"
        )

    lines += [
        "",
        "---",
        "",
        "## Risk Register",
        "",
        "| ID | Risk | Category | Likelihood | Impact | Owner | Early Warning Sign |",
        "|----|------|----------|------------|--------|-------|-------------------|",
    ]
    for r in risks:
        lines.append(
            f"| {r.get('id', '')} | {r.get('risk', '')[:60]}... | "
            f"{r.get('category', '')} | {r.get('likelihood', '')} | "
            f"{r.get('impact', '')} | {r.get('owner', '')} | "
            f"{r.get('early_warning_sign', '')[:50]}... |"
        )

    lines += ["", "### Mitigations", ""]
    for r in risks:
        lines += [
            f"**{r.get('id', '')} — {r.get('risk', '')}**  ",
            f"{r.get('mitigation', '')}",
            "",
        ]

    return "\n".join(lines)


def _assemble_full_package(
    profile: dict,
    chosen: dict,
    executive_brief: str,
    prd: str,
    adr: str,
    sprint_plan: str,
    risk_register: str,
    state: PlannerState,
) -> str:
    agency = profile.get("agency_name", "State Agency")
    today = date.today().strftime("%B %d, %Y")
    competitive = state.get("competitive_landscape", "")

    return f"""# AI Engagement Package
## {agency} — AI Benefits Assistant
**Prepared:** {today}
**Architecture Selected:** {chosen.get("name", "TBD")}

---

## Executive Brief

{executive_brief}

---

{prd}

---

{adr}

---

{sprint_plan}

---

{risk_register}

---

## Market Research Summary

{competitive[:1500] if competitive else "Market research not available."}

---

*This document was generated by the AI Build Planner Agent.*
*Architecture decisions and risk assessments should be validated with the delivery team before customer presentation.*
"""


def _wrap_html(markdown_content: str, agency_name: str) -> str:
    # Simple Markdown → HTML conversion for key elements
    html = markdown_content
    # Headers
    html = re.sub(r'^#### (.+)$', r'<h4>\1</h4>', html, flags=re.MULTILINE)
    html = re.sub(r'^### (.+)$', r'<h3>\1</h3>', html, flags=re.MULTILINE)
    html = re.sub(r'^## (.+)$', r'<h2>\1</h2>', html, flags=re.MULTILINE)
    html = re.sub(r'^# (.+)$', r'<h1>\1</h1>', html, flags=re.MULTILINE)
    # Bold
    html = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', html)
    # Italic
    html = re.sub(r'_(.+?)_', r'<em>\1</em>', html)
    # Horizontal rules
    html = re.sub(r'^---$', r'<hr/>', html, flags=re.MULTILINE)
    # Lists
    html = re.sub(r'^- (.+)$', r'<li>\1</li>', html, flags=re.MULTILINE)
    # Paragraphs (double newlines)
    html = re.sub(r'\n\n', r'</p><p>', html)
    html = f"<p>{html}</p>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1.0"/>
  <title>AI Engagement Package — {agency_name}</title>
  <style>
    body {{ font-family: 'Segoe UI', sans-serif; max-width: 960px; margin: 40px auto; padding: 0 24px; color: #1a1a2e; }}
    h1 {{ color: #16213e; border-bottom: 3px solid #0f3460; padding-bottom: 8px; }}
    h2 {{ color: #0f3460; border-bottom: 1px solid #e0e0e0; padding-bottom: 4px; margin-top: 32px; }}
    h3 {{ color: #533483; margin-top: 24px; }}
    h4 {{ color: #533483; }}
    table {{ border-collapse: collapse; width: 100%; margin: 16px 0; font-size: 0.9em; }}
    th {{ background: #0f3460; color: white; padding: 8px 12px; text-align: left; }}
    td {{ border: 1px solid #ddd; padding: 8px 12px; vertical-align: top; }}
    tr:nth-child(even) {{ background: #f5f5f5; }}
    li {{ margin: 4px 0; }}
    hr {{ border: none; border-top: 2px solid #e0e0e0; margin: 32px 0; }}
    .executive-brief {{ background: #f0f7ff; border-left: 4px solid #0f3460; padding: 20px 24px; border-radius: 4px; }}
    code {{ background: #f4f4f4; padding: 2px 6px; border-radius: 3px; font-family: monospace; }}
    strong {{ color: #0f3460; }}
    footer {{ margin-top: 48px; padding-top: 16px; border-top: 1px solid #ddd; color: #666; font-size: 0.85em; }}
  </style>
</head>
<body>
  {html}
  <footer>
    <p>Generated by AI Build Planner Agent &mdash; {date.today().strftime("%B %d, %Y")}</p>
    <p><em>For internal planning purposes only. Validate with delivery team before customer presentation.</em></p>
  </footer>
</body>
</html>"""


def _default_executive_brief(profile: dict, chosen: dict, state: PlannerState) -> str:
    agency = profile.get("agency_name", "State Agency")
    return f"""**THE PROBLEM**

{agency}'s benefits eligibility workers process 47 cases per week using a 400-page policy manual and a legacy case management system that doesn't surface the information they need. New workers take 6 months to reach proficiency. Error rates in determinations run at 8.3%. Caseloads are growing while staffing is flat.

**THE SOLUTION**

We are building an AI assistant — not a chatbot — that works alongside eligibility workers inside their existing workflow. It answers policy questions with citations, summarizes case files in 2 minutes instead of 20, and flags potential eligibility errors before the worker submits a determination. The worker remains in control of every decision.

Architecture: {chosen.get("name", "Azure OpenAI + Custom RAG")} — built on FedRAMP-authorized cloud infrastructure to meet the agency's compliance requirements without a multi-year ATO process.

**WHAT YOU GET AT MVP**

- Policy Q&A with citations — workers stop reading the manual and start asking questions
- Case file summarization — 20-minute case reviews become 2-minute reviews
- Eligibility pre-check — AI flags potential errors before the worker submits
- Full audit trail — every AI interaction logged for supervisor QA and compliance review

**TIMELINE & INVESTMENT**

{chosen.get("time_to_mvp_weeks", 16)} weeks to production | {chosen.get("cost_range_annual", "$180K-$280K/year")} | Sprint 0 starts with risk validation, not feature development.

**WHAT WE NEED FROM YOU**

- Agency IT to assign a developer to BEACON API in week 1 (this is the critical path)
- State CISO meeting in week 1 to confirm FedRAMP ATO inheritance path
- 3-5 eligibility workers available for co-design sessions starting in Sprint 1
- Union leadership introduction before any worker-facing demo

**TOP RISKS**

- BEACON API: it doesn't exist. Agency IT must build it. This has delayed similar projects 3-6 months. We have a CSV fallback plan, but we need to know by end of Sprint 0.
- Union engagement: workers are the users. If we don't bring them in from day 1, the tool will be built but not used.
- ATO timeline: we're using FedRAMP-authorized infrastructure to shortcut this, but it still requires active state CISO engagement starting now."""

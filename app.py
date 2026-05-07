"""
AI Build Planner Agent — Streamlit Frontend

Step-by-step workflow:
  Step 1: Enter engagement idea (free text or load sample)
  Step 2: Run Phase 1 (discovery → market research → requirements → architecture options)
  Step 3: Human picks architecture option  ← INTERRUPT GATE
  Step 4: Run Phase 2 (data → risk → delivery → output artifacts)
  Step 5: Download complete engagement package
"""

import os
import uuid
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from pathlib import Path

from utils.db import init_db, save_engagement, list_engagements, load_engagement, delete_engagement

load_dotenv()
init_db()

# ─── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="AI Build Planner",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🏗️ AI Build Planner")
    st.caption("Government AI Engagement Accelerator")
    st.divider()

    st.divider()
    st.caption("**What this tool produces:**")
    st.caption("✅ Customer profile & discovery")
    st.caption("✅ Market research with citations")
    st.caption("✅ User stories & success metrics")
    st.caption("✅ 3 architecture options (you pick one)")
    st.caption("✅ Data & API dependency map")
    st.caption("✅ Risk & assumption register")
    st.caption("✅ Sprint plan & team composition")
    st.caption("✅ Executive brief & full PRD")
    st.divider()
    st.caption("Powered by LangGraph + GPT-4o + Tavily")

    # ── Saved engagements ─────────────────────────────────────────────────────
    st.divider()
    st.caption("**Saved Engagements**")
    saved = list_engagements()
    if not saved:
        st.caption("_No saved engagements yet._")
    else:
        for eng in saved:
            date = eng["created_at"][:10]
            cols = st.columns([5, 2, 1])
            cols[0].caption(f"**{eng['agency_name']}**  \n{date}")
            if cols[1].button("Load", key=f"load_{eng['id']}", use_container_width=True):
                rec = load_engagement(eng["id"])
                if rec:
                    st.session_state.phase1_state = rec["state"]
                    st.session_state.phase2_state = rec["state"]
                    st.session_state["raw_idea"] = rec["raw_idea"]
                    st.session_state.thread_id = rec["thread_id"]
                    st.session_state.step = 4
                    st.rerun()
            if cols[2].button("✕", key=f"del_{eng['id']}", use_container_width=True):
                delete_engagement(eng["id"])
                st.rerun()


# ─── Session state initialization ─────────────────────────────────────────────
if "step" not in st.session_state:
    st.session_state.step = 1
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "phase1_state" not in st.session_state:
    st.session_state.phase1_state = None
if "phase2_state" not in st.session_state:
    st.session_state.phase2_state = None
if "graph" not in st.session_state:
    st.session_state.graph = None


def get_graph():
    """Lazy-initialize the LangGraph graph."""
    if st.session_state.graph is None:
        from graph.graph import build_graph
        llm = ChatOpenAI(model="gpt-4o", temperature=0)
        st.session_state.graph = build_graph(llm)
    return st.session_state.graph


# Friendly labels and brief summaries for each agent node
_NODE_LABEL = {
    "discovery_agent":       "Customer discovery",
    "market_research_agent": "Market research",
    "requirements_agent":    "User stories & requirements",
    "architecture_agent":    "Architecture options",
    "architecture_review":   "Architecture review",
    "data_agent":            "Data & API mapping",
    "risk_agent":            "Risk & assumption register",
    "delivery_agent":        "Sprint plan & team composition",
    "output_agent":          "Assembling engagement package",
}


def _node_summary(node_name: str, state: dict) -> str:
    """Return a one-line summary of what the node produced."""
    if node_name == "discovery_agent":
        p = state.get("customer_profile", {})
        agency = p.get("agency_name", "")
        budget = p.get("budget_range", "")
        return f"{agency} | Budget: {budget}" if agency else ""
    if node_name == "market_research_agent":
        n = len(state.get("market_findings", []))
        return f"{n} findings" if n else ""
    if node_name == "requirements_agent":
        n = len(state.get("user_stories", []))
        return f"{n} user stories" if n else ""
    if node_name == "architecture_agent":
        n = len(state.get("architecture_options", []))
        return f"{n} options generated" if n else ""
    if node_name == "data_agent":
        n = len(state.get("data_sources", []))
        return f"{n} data sources mapped" if n else ""
    if node_name == "risk_agent":
        r = len(state.get("risks", []))
        a = len(state.get("assumptions", []))
        return f"{r} risks | {a} assumptions" if r or a else ""
    if node_name == "delivery_agent":
        n = len(state.get("sprint_plan", []))
        return f"{n} sprints planned" if n else ""
    if node_name == "output_agent":
        return "package ready"
    return ""


SAMPLE_IDEA = """Bay State Department of Social Services wants to build an AI assistant
for their 1,200 benefits eligibility workers who process SNAP, Medicaid, and
unemployment insurance cases.

Workers currently spend 30-40% of their time searching a 1,000+ page policy manual
and averaging 47 minutes per case review. The agency is under a federal corrective
action plan — they need to reduce their 8.3% determination error rate to below 3%
within 18 months.

They have an Azure enterprise agreement and use Active Directory for SSO.
Their legacy case management system is called BEACON (built in 2003, no API).
Budget is $1.8M over 2 years. They need MVP in 6 months.

Compliance requirements: FedRAMP Moderate minimum, HIPAA (Medicaid data), ADA Section 508.
The eligibility workers union (SEIU Local 509) must be engaged early.
"""

# ─── Step 1: Engagement Idea ──────────────────────────────────────────────────
st.title("🏗️ AI Build Planner Agent")
st.caption("From engagement idea to full delivery plan — in minutes, not weeks.")

if st.session_state.step >= 1:
    st.header("Step 1: Describe the Engagement")

    col1, col2 = st.columns([3, 1])
    with col1:
        raw_idea = st.text_area(
            "Describe the customer problem and context",
            height=200,
            placeholder="Describe the agency, the problem they're trying to solve, any known constraints (budget, timeline, compliance requirements, existing systems)...",
            value=st.session_state.get("raw_idea", ""),
        )
    # Persist whatever is currently in the box so it survives reruns
    st.session_state["raw_idea"] = raw_idea
    with col2:
        st.markdown("**Quick start:**")
        if st.button("Load Bay State DSS Example", use_container_width=True):
            st.session_state["raw_idea"] = SAMPLE_IDEA
            st.rerun()

        # Try to load from file
        sample_path = Path("data/sample_engagements/bay_state_dss_engagement.txt")
        if sample_path.exists():
            if st.button("Load Full Engagement Brief", use_container_width=True):
                st.session_state["raw_idea"] = sample_path.read_text()
                st.rerun()

    if not os.getenv("OPENAI_API_KEY"):
        st.warning("OPENAI_API_KEY environment variable is not set.")
    if st.button("▶ Run Phase 1 — Discover & Architect", type="primary", disabled=not os.getenv("OPENAI_API_KEY")):
        if not raw_idea.strip():
            st.error("Please describe the engagement before running.")
        else:
            st.session_state.step = 2
            st.session_state.thread_id = str(uuid.uuid4())  # Fresh thread
            st.session_state.phase1_state = None
            st.session_state.phase2_state = None

            with st.status("Running Phase 1...", expanded=True) as status:
                try:
                    from graph.graph import stream_phase1
                    graph = get_graph()
                    final_state = None
                    for node_name, state in stream_phase1(
                        graph, raw_idea.strip(), st.session_state.thread_id
                    ):
                        label = _NODE_LABEL.get(node_name, node_name)
                        summary = _node_summary(node_name, state)
                        detail = f" — {summary}" if summary else ""
                        st.write(f"✓ {label}{detail}")
                        final_state = state
                    status.update(label="Phase 1 complete", state="complete", expanded=False)
                    st.session_state.phase1_state = final_state
                    st.rerun()
                except Exception as e:
                    status.update(label="Phase 1 failed", state="error")
                    st.error(f"Phase 1 failed: {e}")
                    st.session_state.step = 1

# ─── Step 2: Phase 1 Results + Architecture Picker ────────────────────────────
if st.session_state.step >= 2 and st.session_state.phase1_state:
    state = st.session_state.phase1_state
    profile = state.get("customer_profile", {})

    st.divider()
    st.header("Step 2: Phase 1 Results")

    # ── Customer Profile ──────────────────────────────────────────────────────
    with st.expander("🏛️ Customer Profile", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Agency", profile.get("agency_name", "—"))
            st.metric("Budget", profile.get("budget_range", "—"))
            st.metric("AI Maturity", profile.get("ai_maturity", "—"))
        with col2:
            st.metric("Timeline", profile.get("timeline_pressure", "—"))
            st.metric("Cloud", profile.get("cloud_preference", "—"))
            st.metric("Open Source", profile.get("open_source_appetite", "—"))
        with col3:
            compliance = profile.get("compliance_requirements", [])
            st.markdown("**Compliance:**")
            for c in compliance:
                st.caption(f"• {c}")

        if profile.get("problem_statement"):
            st.markdown("**Problem Statement:**")
            st.info(profile.get("problem_statement"))

        if profile.get("pain_points"):
            st.markdown("**Pain Points:**")
            for p in profile.get("pain_points", []):
                st.caption(f"• {p}")

    # ── Market Research ───────────────────────────────────────────────────────
    market_findings = state.get("market_findings", [])
    if market_findings:
        with st.expander(f"🔍 Market Research ({len(market_findings)} findings)"):
            for finding in market_findings:
                st.markdown(f"**{finding.get('name', '')}**")
                st.caption(finding.get("description", ""))
                if finding.get("relevance"):
                    st.caption(f"_Relevance: {finding.get('relevance')}_")
                if finding.get("url"):
                    st.caption(f"Source: {finding.get('url')}")
                st.divider()

    # ── User Stories ──────────────────────────────────────────────────────────
    user_stories = state.get("user_stories", [])
    if user_stories:
        with st.expander(f"📋 User Stories ({len(user_stories)} stories)"):
            must_haves = [s for s in user_stories if s.get("priority") == "must-have"]
            should_haves = [s for s in user_stories if s.get("priority") == "should-have"]
            nice_to_haves = [s for s in user_stories if s.get("priority") == "nice-to-have"]

            if must_haves:
                st.markdown("**MUST-HAVE**")
                for s in must_haves:
                    with st.container():
                        cols = st.columns([1, 6, 1, 1])
                        cols[0].code(s.get("id", ""))
                        cols[1].caption(s.get("story", ""))
                        cols[2].caption(f"Sprint {s.get('sprint', '?')}")
                        cols[3].caption(f"{s.get('story_points', '?')}pts")

            if should_haves:
                st.markdown("**SHOULD-HAVE**")
                for s in should_haves:
                    cols = st.columns([1, 6, 1, 1])
                    cols[0].code(s.get("id", ""))
                    cols[1].caption(s.get("story", ""))
                    cols[2].caption(f"Sprint {s.get('sprint', '?')}")
                    cols[3].caption(f"{s.get('story_points', '?')}pts")

    # ── Architecture Options — HUMAN PICKS HERE ───────────────────────────────
    arch_options = state.get("architecture_options", [])
    if arch_options:
        st.divider()
        st.header("Step 3: Pick an Architecture")
        st.markdown(
            "Review the three options below. **Your choice determines the sprint plan, "
            "team composition, and budget.** Pick the one that best fits the customer's "
            "constraints."
        )

        # Show architecture cards
        cols = st.columns(len(arch_options))
        for i, opt in enumerate(arch_options):
            with cols[i]:
                is_recommended = opt.get("recommended", False)
                border_color = "#0f3460" if is_recommended else "#dddddd"
                label = f"{'⭐ ' if is_recommended else ''}{opt.get('name', opt.get('id', ''))}"
                st.markdown(
                    f"<div style='border: 2px solid {border_color}; border-radius: 8px; "
                    f"padding: 16px; margin-bottom: 8px;'>"
                    f"<strong>{label}</strong></div>",
                    unsafe_allow_html=True,
                )
                st.caption(opt.get("summary", ""))
                st.metric("Timeline", f"{opt.get('time_to_mvp_weeks', '?')} weeks")
                st.metric("Annual Cost", opt.get("cost_range_annual", "—"))
                st.metric("Risk", opt.get("risk_level", "—").upper())

                with st.expander("Details"):
                    st.markdown("**Compliance:**")
                    st.caption(opt.get("compliance_posture", ""))
                    st.markdown("**Strengths:**")
                    for s in opt.get("strengths", []):
                        st.caption(f"✓ {s}")
                    st.markdown("**Weaknesses:**")
                    for w in opt.get("weaknesses", []):
                        st.caption(f"✗ {w}")
                    st.markdown("**Components:**")
                    for c in opt.get("components", []):
                        st.caption(f"• {c}")

        # Architecture selector
        option_labels = {
            opt.get("id", ""): f"{opt.get('id')} — {opt.get('name', '')}"
            for opt in arch_options
        }
        recommended_id = next(
            (o.get("id") for o in arch_options if o.get("recommended")),
            arch_options[0].get("id") if arch_options else "OPT-A",
        )

        chosen_id = st.selectbox(
            "Select architecture",
            options=list(option_labels.keys()),
            format_func=lambda x: option_labels[x],
            index=list(option_labels.keys()).index(recommended_id),
        )

        reviewer_notes = st.text_area(
            "Notes for the delivery team (optional)",
            placeholder="e.g. Customer prefers OPT-A but wants to confirm Azure Government pricing before committing. BEACON API is a showstopper — plan for CSV fallback as primary path.",
            height=80,
        )

        if st.button(
            f"▶ Run Phase 2 with {chosen_id} — Generate Sprint Plan & Artifacts",
            type="primary",
            disabled=bool(st.session_state.phase2_state),
        ):
            st.session_state.step = 4
            with st.status("Running Phase 2...", expanded=True) as status:
                try:
                    from graph.graph import stream_phase2
                    graph = get_graph()
                    final_state = None
                    for node_name, state in stream_phase2(
                        graph,
                        chosen_id,
                        reviewer_notes,
                        st.session_state.thread_id,
                    ):
                        label = _NODE_LABEL.get(node_name, node_name)
                        summary = _node_summary(node_name, state)
                        detail = f" — {summary}" if summary else ""
                        st.write(f"✓ {label}{detail}")
                        final_state = state
                    status.update(label="Engagement package ready", state="complete", expanded=False)
                    st.session_state.phase2_state = final_state
                    agency = (final_state.get("customer_profile") or {}).get("agency_name", "Unknown Agency")
                    save_engagement(
                        agency_name=agency,
                        thread_id=st.session_state.thread_id,
                        raw_idea=st.session_state.get("raw_idea", ""),
                        state=final_state,
                    )
                    st.rerun()
                except Exception as e:
                    status.update(label="Phase 2 failed", state="error")
                    st.error(f"Phase 2 failed: {e}")
                    st.session_state.step = 2

# ─── Step 4: Phase 2 Results ──────────────────────────────────────────────────
if st.session_state.step >= 4 and st.session_state.phase2_state:
    state = st.session_state.phase2_state
    profile = state.get("customer_profile", {})
    chosen = state.get("chosen_architecture", {})

    st.divider()
    st.header("Step 4: Engagement Package Ready")

    # ── Executive Brief ───────────────────────────────────────────────────────
    executive_brief = state.get("executive_brief", state.get("executive_brief_md", ""))
    if executive_brief:
        with st.expander("📄 Executive Brief (1-pager for sponsor)", expanded=True):
            st.markdown(executive_brief)

    # ── Sprint Plan ───────────────────────────────────────────────────────────
    sprint_plan = state.get("sprint_plan", [])
    if sprint_plan:
        with st.expander(f"🗓️ Sprint Plan ({len(sprint_plan)} sprints | {state.get('total_duration_weeks', '?')} weeks)", expanded=True):
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("**MVP Scope:**")
                for item in state.get("mvp_scope", []):
                    st.caption(f"✅ {item}")
            with col2:
                st.markdown("**Phase 2 Backlog:**")
                for item in state.get("phase2_backlog", []):
                    st.caption(f"📋 {item}")

            st.divider()
            for sprint in sprint_plan:
                num = sprint.get("sprint_number", "?")
                theme = sprint.get("theme", "")
                weeks = sprint.get("weeks", "")
                sprint_label = f"Sprint {num} — {theme} ({weeks})"
                with st.container():
                    st.markdown(f"**{sprint_label}**")
                    cols = st.columns(2)
                    with cols[0]:
                        st.caption("**Goals:**")
                        for g in sprint.get("goals", []):
                            st.caption(f"• {g}")
                    with cols[1]:
                        st.caption("**Deliverables:**")
                        for d in sprint.get("deliverables", []):
                            st.caption(f"✓ {d}")
                    stories = sprint.get("user_stories", [])
                    if stories:
                        st.caption(f"_Stories: {', '.join(stories)}_")
                    st.divider()

    # ── Team Composition ──────────────────────────────────────────────────────
    team = state.get("team_composition", [])
    if team:
        with st.expander("👥 Team Composition"):
            for member in team:
                cols = st.columns([3, 2, 2, 4])
                cols[0].markdown(f"**{member.get('role', '')}**")
                cols[1].caption(member.get("allocation", ""))
                cols[2].caption(member.get("duration", ""))
                cols[3].caption(member.get("notes", ""))

    # ── Risk Register ─────────────────────────────────────────────────────────
    risks = state.get("risks", [])
    assumptions = state.get("assumptions", [])
    blocking = state.get("blocking_unknowns", [])

    if risks or blocking:
        with st.expander(f"⚠️ Risk & Assumption Register ({len(risks)} risks | {len(assumptions)} assumptions)"):
            if blocking:
                st.markdown("**🚨 Blocking Unknowns — Must Resolve in Sprint 0:**")
                for b in blocking:
                    st.error(f"• {b}")

            if risks:
                high_risks = [r for r in risks if r.get("likelihood") == "high" and r.get("impact") == "high"]
                if high_risks:
                    st.markdown(f"**High/High Risks ({len(high_risks)}):**")
                    for r in high_risks:
                        with st.container():
                            st.markdown(f"**{r.get('id', '')}** — {r.get('risk', '')}")
                            st.caption(f"Owner: {r.get('owner', '—')} | Early warning: {r.get('early_warning_sign', '—')}")
                            st.caption(f"Mitigation: {r.get('mitigation', '')}")

    # ── Data Sources ──────────────────────────────────────────────────────────
    data_sources = state.get("data_sources", [])
    api_deps = state.get("api_dependencies", [])
    if data_sources:
        with st.expander(f"🗄️ Data Map ({len(data_sources)} sources | {len(api_deps)} API dependencies)"):
            for ds in data_sources:
                pii = ds.get("pii_sensitivity", "none")
                pii_color = "🔴" if "sensitive" in pii else "🟡" if pii == "pii" else "🟢"
                st.markdown(f"{pii_color} **{ds.get('name', '')}**")
                st.caption(
                    f"Type: {ds.get('type', '')} | Owner: {ds.get('owner', '')} | "
                    f"PII: {pii} | Availability: {ds.get('availability', '')}"
                )
                if ds.get("compliance_notes"):
                    st.caption(f"_⚖️ {ds.get('compliance_notes')}_")

    # ── Download artifacts ────────────────────────────────────────────────────
    st.divider()
    st.header("Download Artifacts")

    full_md = state.get("full_package_markdown", state.get("final_package_md", ""))
    full_html = state.get("full_package_html", state.get("final_package_html", ""))
    agency = profile.get("agency_name", "agency").replace(" ", "_").lower()

    col1, col2, col3 = st.columns(3)
    with col1:
        if full_md:
            st.download_button(
                "⬇️ Full Package (Markdown)",
                data=full_md,
                file_name=f"{agency}_engagement_package.md",
                mime="text/markdown",
                use_container_width=True,
            )
    with col2:
        if full_html:
            st.download_button(
                "⬇️ Full Package (HTML)",
                data=full_html,
                file_name=f"{agency}_engagement_package.html",
                mime="text/html",
                use_container_width=True,
            )
    with col3:
        prd = state.get("prd_document", state.get("prd_md", ""))
        if prd:
            st.download_button(
                "⬇️ PRD Only (Markdown)",
                data=prd,
                file_name=f"{agency}_prd.md",
                mime="text/markdown",
                use_container_width=True,
            )

    # ── Start Over ────────────────────────────────────────────────────────────
    st.divider()
    if st.button("🔄 Start New Engagement", use_container_width=True):
        for key in ["step", "phase1_state", "phase2_state", "graph", "thread_id", "raw_idea"]:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()

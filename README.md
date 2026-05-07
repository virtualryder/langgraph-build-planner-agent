# AI Build Planner Agent

**Government AI Engagement Accelerator** — From a free-text engagement idea to a full delivery package in minutes.

A LangGraph multi-agent workflow that produces the artifacts a delivery team walks into a first stakeholder meeting with: customer discovery, market research, user stories, three architecture options, a sprint plan, risk register, and a complete PRD.

Built for the scenario where a state government agency asks: *"Can you help us build AI for our benefits workers?"* — and you need to come back in 48 hours with a credible plan.

---

## What it produces

| Artifact | Description |
|----------|-------------|
| **Customer Profile** | Structured discovery: agency, budget, timeline, compliance, pain points |
| **Market Research** | Tavily-powered search for similar deployments, vendor options, failure case studies |
| **User Stories** | 10-14 stories with acceptance criteria, priority, story points |
| **3 Architecture Options** | Buy-heavy, balanced, build-heavy — with cost, timeline, compliance posture |
| **Data & API Map** | Every data source, PII sensitivity, API dependencies (what exists, what needs to be built) |
| **Risk & Assumption Register** | 10 risks, 10 assumptions with confidence scores — the ones that kill projects |
| **Sprint Plan** | Sprint 0 (always), feature sprints, hardening, go-live |
| **Executive Brief** | 1-page sponsor summary in plain language |
| **Full PRD** | Complete product requirements document |
| **Architecture Decision Record** | ADR for the chosen option |
| **Full Package (HTML + MD)** | Downloadable engagement package |

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     PHASE 1 (Sequential)                        │
│                                                                 │
│  discovery_agent → market_research_agent → requirements_agent   │
│       │                  │                        │             │
│  CustomerProfile    Tavily web search        UserStories        │
│  (LLM extract)    (or simulated fallback)    NFRs, Metrics      │
│                                                                 │
│                    ↓                                            │
│           architecture_agent                                    │
│        (3 options: buy/balanced/build)                          │
│                                                                 │
│           ════════════════════                                  │
│           ◀  HUMAN INTERRUPT  ▶  Pick architecture option       │
│           ════════════════════                                  │
└─────────────────────────────────────────────────────────────────┘
                         │
                         │ (chosen_architecture_id injected)
                         ▼
┌─────────────────────────────────────────────────────────────────┐
│                     PHASE 2 (Sequential)                        │
│                                                                 │
│  data_agent → risk_agent → delivery_agent → output_agent        │
│      │             │             │               │              │
│  DataSources    Assumptions   SprintPlan    ExecutiveBrief      │
│  API deps       Risks         MVP scope     PRD + ADR           │
│  PII map        Blockers      Team comp     HTML package        │
└─────────────────────────────────────────────────────────────────┘
```

### Human-in-the-Loop Gate

The graph pauses **before** the `architecture_review` node using LangGraph's `interrupt_before`. The Streamlit UI presents three architecture cards. When the user selects one:

```python
# Streamlit injects the human's choice into graph state
graph.update_state(
    config,
    {"chosen_architecture_id": "OPT-A", "review_status": "approved"},
    as_node="architecture_review",
)

# Graph resumes from the interrupt point
graph.invoke(None, config)
```

---

## Scenario

The included sample scenario: **Bay State Department of Social Services**

- 1,200 eligibility workers processing SNAP, Medicaid, and UI cases
- 47-minute average case review (target: 20 min)
- 8.3% determination error rate (federal mandate: <3% in 18 months)
- Legacy BEACON case management system (2003, no API)
- Azure enterprise agreement, SEIU union, FedRAMP Moderate required

---

## Stack

| Component | Technology |
|-----------|-----------|
| Agent orchestration | LangGraph (StateGraph + MemorySaver + interrupt_before) |
| LLM | GPT-4o via LangChain |
| Web research | Tavily (graceful offline fallback) |
| Knowledge base | ChromaDB + OpenAI embeddings |
| Frontend | Streamlit |
| Observability | LangSmith (optional) |

---

## Quick Start

### Local

```bash
cd 05-build-planner-agent
pip install -r requirements.txt
cp .env.example .env
# Edit .env with your OpenAI API key

streamlit run app.py
```

### Deploy to Railway

1. Push this repo to GitHub (the `.streamlit/config.toml` and `Procfile` are already included).
2. Create a new Railway project → **Deploy from GitHub repo** → select this repo.
3. In Railway → **Variables**, add:
   - `OPENAI_API_KEY` — required
   - `TAVILY_API_KEY` — optional (enables live market research)
   - `LANGCHAIN_API_KEY` — optional (enables LangSmith tracing)
   - `DB_PATH` — set to `/data/engagements.db` after adding a volume (see below)
4. Railway auto-detects the `Procfile` and starts Streamlit on the assigned port.

#### Persistent engagement storage (Railway Volume)

Saved engagements are stored in SQLite. To persist them across deploys:

1. In your Railway project → **Volumes** → **Add Volume**
2. Set the mount path to `/data`
3. Add env var `DB_PATH=/data/engagements.db`

Without a volume, engagements save fine within a session but are cleared on redeploy. Locally, they save to `data/engagements.db` automatically.

> **Note on ChromaDB:** Railway's filesystem is ephemeral. On each cold start the vector store re-ingests the bundled knowledge base (takes ~10 seconds on first query). No data is lost because all source documents are committed to the repo.

**Without Tavily:** Market research uses realistic simulated findings (6 curated case studies + vendor data). No degradation in demo quality.

**Without LangSmith:** Tracing simply doesn't run. Remove `LANGCHAIN_TRACING_V2` from `.env`.

---

## Project Structure

```
05-build-planner-agent/
├── app.py                          # Streamlit frontend
├── graph/
│   ├── state.py                    # PlannerState TypedDict (all sub-schemas)
│   ├── graph.py                    # Graph assembly + run_phase1/run_phase2
│   ├── nodes.py                    # Node factory functions (LLM injection via closure)
│   └── edges.py                    # Conditional routing
├── agents/
│   ├── discovery.py                # CustomerProfile extraction from free text
│   ├── market_research.py          # Tavily research + synthesis
│   ├── requirements.py             # User stories, success metrics, NFRs
│   ├── architecture.py             # 3 architecture options (buy/balanced/build)
│   ├── data_agent.py               # Data sources, API dependencies, PII map
│   ├── risk_agent.py               # Assumption + risk registers
│   ├── delivery.py                 # Sprint plan, team composition
│   └── output.py                   # Artifact assembly (PRD, ADR, HTML package)
├── rag/
│   ├── vectorstore.py              # ChromaDB ingest + load
│   └── retriever.py                # Retrieval for engagement context
├── data/
│   ├── sample_engagements/         # Bay State DSS scenario
│   └── knowledge_base/
│       ├── reference_architectures/ # Azure OpenAI FedRAMP pattern
│       ├── case_studies/           # Colorado PEAK (success), CA EDD (failure)
│       └── estimation_guides/      # Sprint velocity, team costs, ATO timelines
├── tests/
│   └── test_graph.py               # Pytest suite (no API keys required)
└── requirements.txt
```

---

## Running Tests

```bash
cd 05-build-planner-agent
pytest tests/ -v
```

Tests mock the LLM — no API keys required. All agents have robust fallback implementations that activate when LLM calls fail.

---

## Key Design Decisions

**Why Sprint 0 is non-negotiable:** Every government AI project has the same three blocking unknowns (API readiness, ATO path, union/stakeholder alignment). Sprint 0 exists to validate these before the team writes production code. The agents surface this explicitly.

**Why 3 architecture options:** Delivery teams often come to customers with one recommendation, which feels like a sales pitch. Three options with explicit tradeoffs gives the customer agency and demonstrates that the recommendation was earned, not assumed.

**Why the human gate is after architecture, not after requirements:** Requirements are internal to the delivery team. Architecture involves cost commitments, vendor choices, and build-vs-buy decisions that the customer sponsor must own.

**Why the assumption register has confidence scores:** Low-confidence assumptions are blocking items. Making them explicit before sprint planning starts is the difference between experienced delivery and junior consulting.

---

*Part of the [LangGraph Agentic Application Portfolio](https://github.com/virtualryder)*

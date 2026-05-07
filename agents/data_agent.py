"""
Data Agent — identify data sources, API dependencies, and data risks.

For a government AI system this is where most projects fail:
  - PII data handling requirements
  - Legacy system API availability
  - Data freshness / staleness for RAG
  - Consent and data use authority
"""

import json
import re
from typing import Any

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage

from graph.state import PlannerState


DATA_PROMPT = """You are a data architect assessing data requirements for a government AI deployment.

AGENCY: {agency_name}
SOLUTION: AI assistant for benefits eligibility workers
CHOSEN ARCHITECTURE: {architecture_name}
EXISTING SYSTEMS: {existing_systems}
DATA AVAILABLE: {data_available}
COMPLIANCE: {compliance_requirements}

Identify all data sources and API dependencies needed to build this system.
For a government benefits AI, be thorough about PII handling — this is where auditors focus.

Return JSON:
{{
  "data_sources": [
    {{
      "name": "BEACON Case Management System",
      "type": "database",
      "owner": "Agency IT",
      "access_method": "REST API (must be developed) or direct DB read (requires DBA approval)",
      "pii_sensitivity": "sensitive-pii",
      "availability": "needs development",
      "estimated_volume": "2.4M case records, ~50K active cases",
      "compliance_notes": "PII data subject to state privacy law and HIPAA for Medicaid cases. Data use agreement required."
    }}
  ],
  "api_dependencies": [
    {{
      "name": "BEACON Case Management API",
      "purpose": "Retrieve case data for summarization and eligibility check",
      "status": "does not exist — must be built",
      "estimated_build_weeks": 4,
      "owner": "Agency IT / vendor",
      "risk": "Critical path — delays here delay everything"
    }}
  ],
  "data_risks": [
    "BEACON does not have a documented API — integration approach must be confirmed in sprint 0",
    "Policy documents are updated irregularly — RAG knowledge base will go stale without automated refresh",
    "PII in case summaries must be masked before any logging or monitoring"
  ],
  "rag_knowledge_base": {{
    "sources": ["State SNAP policy manual (PDF)", "Medicaid eligibility rules", "Prior determination letters"],
    "estimated_documents": 2400,
    "update_frequency": "Monthly for policy docs, real-time for case data",
    "ingestion_pipeline": "Automated: Azure Blob Storage → Document Intelligence → Azure AI Search"
  }},
  "data_summary": "Narrative summary of data landscape and top risks"
}}
"""


def data_agent(state: PlannerState, llm: ChatOpenAI) -> dict[str, Any]:
    """
    LangGraph node: Identify data sources, APIs, and data-related risks.
    """
    print("[Data Agent] Mapping data sources and API dependencies...")

    profile = state.get("customer_profile", {})
    arch_options = state.get("architecture_options", [])
    chosen_id = state.get("chosen_architecture_id", "OPT-A")
    chosen_arch = next((o for o in arch_options if o.get("id") == chosen_id),
                       arch_options[0] if arch_options else {})

    try:
        response = llm.invoke([
            SystemMessage(content="You are a data architect for government AI deployments."),
            HumanMessage(content=DATA_PROMPT.format(
                agency_name=profile.get("agency_name", "State Agency"),
                architecture_name=chosen_arch.get("name", "Azure OpenAI + Custom RAG"),
                existing_systems=", ".join(profile.get("existing_systems", [])),
                data_available=", ".join(profile.get("data_available", [])),
                compliance_requirements=", ".join(profile.get("compliance_requirements", [])),
            )),
        ])
        content = response.content.strip()
        json_match = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", content)
        if json_match:
            content = json_match.group(1)
        data = json.loads(content)

    except Exception as e:
        print(f"[Data Agent] LLM error: {e}")
        data = _default_data()

    print(f"[Data Agent] {len(data.get('data_sources', []))} data sources | "
          f"{len(data.get('api_dependencies', []))} API dependencies | "
          f"{len(data.get('data_risks', []))} data risks")

    return {
        "data_sources": data.get("data_sources", []),
        "api_dependencies": data.get("api_dependencies", []),
        "data_risks": data.get("data_risks", []),
        "data_summary": data.get("data_summary", ""),
        "current_node": "data_agent",
    }


def _default_data() -> dict:
    return {
        "data_sources": [
            {
                "name": "BEACON Case Management System",
                "type": "database",
                "owner": "Agency IT",
                "access_method": "REST API (must be developed)",
                "pii_sensitivity": "sensitive-pii",
                "availability": "needs development",
                "estimated_volume": "2.4M case records, ~50K active cases",
                "compliance_notes": "PII subject to state privacy law. HIPAA applies to Medicaid cases. Data use agreement required.",
            },
            {
                "name": "State Policy Manual (SNAP, Medicaid, Unemployment)",
                "type": "file",
                "owner": "Policy Division",
                "access_method": "PDF download from intranet, monthly update",
                "pii_sensitivity": "none",
                "availability": "available now",
                "estimated_volume": "~2,400 pages across 3 programs",
                "compliance_notes": "No PII. Can be ingested directly into RAG knowledge base.",
            },
            {
                "name": "Prior Determination Letters",
                "type": "file",
                "owner": "Records Management",
                "access_method": "Scanned PDFs in state document management system",
                "pii_sensitivity": "sensitive-pii",
                "availability": "needs procurement/approval",
                "estimated_volume": "~180K letters/year",
                "compliance_notes": "Contains applicant PII. Must be anonymized before use in RAG.",
            },
        ],
        "api_dependencies": [
            {
                "name": "BEACON Case Management API",
                "purpose": "Retrieve case data for summarization and eligibility check",
                "status": "does not exist — must be built by agency IT",
                "estimated_build_weeks": 6,
                "owner": "Agency IT",
                "risk": "CRITICAL PATH — this is the single biggest delivery risk",
            },
            {
                "name": "Azure OpenAI Service API",
                "purpose": "LLM inference (GPT-4o)",
                "status": "available — requires Azure Government subscription",
                "estimated_build_weeks": 0,
                "owner": "Platform team",
                "risk": "Low — well-documented, FedRAMP authorized",
            },
            {
                "name": "USDA FNS Policy API",
                "purpose": "Federal SNAP policy updates",
                "status": "publicly available",
                "estimated_build_weeks": 1,
                "owner": "Platform team",
                "risk": "Low",
            },
        ],
        "data_risks": [
            "BEACON API does not exist — agency IT must build it, typically takes 3-6 months. This is the #1 delivery risk.",
            "Policy documents updated monthly — need automated ingestion pipeline or RAG will go stale",
            "Prior determination letters contain PII — anonymization pipeline required before RAG ingestion",
            "No data dictionary for BEACON fields — reverse engineering required for integration",
            "Medicaid data subject to HIPAA — separate Business Associate Agreement (BAA) required with Azure",
        ],
        "data_summary": (
            "The data landscape has one critical risk: the BEACON case management system has no documented API. "
            "Everything else is manageable. Policy documents are available but need automated refresh. "
            "PII handling for prior determination letters requires anonymization before RAG ingestion. "
            "The BEACON API build timeline will likely be the project's critical path."
        ),
    }

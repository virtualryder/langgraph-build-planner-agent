"""
RAG retriever for the Build Planner Agent.

Retrieves relevant context from the knowledge base to augment agent prompts with:
- Reference architecture patterns for similar engagements
- Government AI case studies (what worked, what failed)
- Estimation guides (FTE costs, typical sprint velocities)
- Compliance reference material (FedRAMP, FISMA, ADA 508)
"""

from langchain_chroma import Chroma
from langchain.schema import Document


def retrieve_for_engagement(
    vectorstore: Chroma,
    agency_type: str = "state government",
    problem_domain: str = "benefits eligibility",
    compliance_requirements: list[str] | None = None,
) -> str:
    """
    Run multiple targeted queries and return consolidated context string.
    Used to enrich agent prompts with relevant KB material.
    """
    if compliance_requirements is None:
        compliance_requirements = ["FedRAMP", "FISMA"]

    compliance_str = ", ".join(compliance_requirements)

    queries = [
        f"government AI deployment case study {problem_domain}",
        f"reference architecture {agency_type} AI system",
        f"FedRAMP {compliance_str} compliance AI cloud deployment",
        f"sprint estimation government AI project team composition",
        f"AI project risks government benefits social services",
        f"RAG retrieval augmented generation policy documents",
    ]

    seen_sources = set()
    all_docs: list[Document] = []

    for query in queries:
        try:
            results = vectorstore.similarity_search(query, k=2)
            for doc in results:
                source = doc.metadata.get("source", "")
                if source not in seen_sources:
                    seen_sources.add(source)
                    all_docs.append(doc)
        except Exception:
            pass

    if not all_docs:
        return ""

    context_parts = []
    for doc in all_docs[:8]:  # Cap at 8 chunks to stay within prompt budget
        category = doc.metadata.get("category", "reference")
        filename = doc.metadata.get("filename", "")
        context_parts.append(
            f"[{category.upper()} — {filename}]\n{doc.page_content.strip()}"
        )

    return "\n\n---\n\n".join(context_parts)


def retrieve_architecture_patterns(
    vectorstore: Chroma,
    architecture_name: str,
) -> str:
    """Retrieve reference patterns for a specific architecture choice."""
    queries = [
        f"{architecture_name} architecture pattern",
        f"Azure OpenAI FedRAMP government deployment pattern",
        f"RAG architecture government compliance",
    ]

    seen = set()
    docs: list[Document] = []
    for query in queries:
        try:
            for doc in vectorstore.similarity_search(query, k=2):
                src = doc.metadata.get("source", "")
                if src not in seen:
                    seen.add(src)
                    docs.append(doc)
        except Exception:
            pass

    if not docs:
        return ""

    return "\n\n".join(d.page_content.strip() for d in docs[:4])

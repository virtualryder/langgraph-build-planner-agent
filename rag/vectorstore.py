"""
ChromaDB vector store for the Build Planner Agent.

Stores reference architectures, government AI case studies, and estimation guides
to give the agents relevant context without hallucinating details.
"""

import os
from pathlib import Path
from typing import Optional

from langchain_openai import OpenAIEmbeddings
from langchain_chroma import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.schema import Document


COLLECTION_NAME = "build_planner_kb"
DEFAULT_KB_PATH = Path(__file__).parent.parent / "data" / "knowledge_base"
DEFAULT_PERSIST_PATH = Path(__file__).parent.parent / "data" / ".chroma_db"


def get_vectorstore(
    kb_path: Optional[Path] = None,
    persist_path: Optional[Path] = None,
    force_reingest: bool = False,
) -> Chroma:
    """
    Load or create the ChromaDB vector store.

    On first run, ingests all .txt and .md files from the knowledge base directory.
    On subsequent runs, loads the existing collection.
    """
    kb_path = kb_path or DEFAULT_KB_PATH
    persist_path = persist_path or DEFAULT_PERSIST_PATH

    embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    vectorstore = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(persist_path),
    )

    # Check if already populated
    existing_count = vectorstore._collection.count()
    if existing_count > 0 and not force_reingest:
        print(f"[VectorStore] Loaded existing collection: {existing_count} chunks")
        return vectorstore

    # Ingest knowledge base
    docs = _load_knowledge_base(kb_path)
    if not docs:
        print("[VectorStore] No documents found in knowledge base — using empty store")
        return vectorstore

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_documents(docs)

    vectorstore.add_documents(chunks)
    print(f"[VectorStore] Ingested {len(docs)} documents → {len(chunks)} chunks")

    return vectorstore


def _load_knowledge_base(kb_path: Path) -> list[Document]:
    """Walk the knowledge base directory and load all text files."""
    docs = []
    if not kb_path.exists():
        return docs

    for file_path in kb_path.rglob("*.txt"):
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            if not text.strip():
                continue
            # Use subdirectory as category metadata
            category = file_path.parent.name
            docs.append(Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "filename": file_path.name,
                    "category": category,
                },
            ))
        except Exception as e:
            print(f"[VectorStore] Error reading {file_path}: {e}")

    for file_path in kb_path.rglob("*.md"):
        try:
            text = file_path.read_text(encoding="utf-8", errors="ignore")
            if not text.strip():
                continue
            category = file_path.parent.name
            docs.append(Document(
                page_content=text,
                metadata={
                    "source": str(file_path),
                    "filename": file_path.name,
                    "category": category,
                },
            ))
        except Exception as e:
            print(f"[VectorStore] Error reading {file_path}: {e}")

    return docs

"""Indexing Agent – Parses and indexes invoice documents in the vector DB."""

from invoice_auditor.mcp_client import invoke_tool


def run(text: str, doc_id: str, metadata: dict | None = None) -> dict:
    """Indexes a document's text into the vector store for RAG retrieval."""
    return invoke_tool(
        "vector_indexer_tool",
        {"text": text, "doc_id": doc_id, "metadata": metadata},
        caller="rag_indexing_agent",
    )

"""Retrieval Agent – Performs semantic search for relevant invoice data."""

from invoice_auditor.mcp_client import invoke_tool


def run(query: str, top_k: int = 10) -> list[dict]:
    """Searches the vector store for chunks relevant to the query."""
    return invoke_tool(
        "semantic_retriever_tool",
        {"query": query, "top_k": top_k},
        caller="rag_retrieval_agent",
    )

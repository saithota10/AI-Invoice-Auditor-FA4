"""Augmentation Agent – Re-ranks chunks based on relevance scores."""

from invoice_auditor.mcp_client import invoke_tool


def run(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """Re-ranks retrieved chunks for better context quality."""
    return invoke_tool(
        "chunk_ranker_tool",
        {"query": query, "chunks": chunks, "top_k": top_k},
        caller="rag_augmentation_agent",
    )

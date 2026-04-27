"""Reflection Agent – Evaluates RAG responses using the RAG Triad metrics."""

from invoice_auditor.mcp_client import invoke_tool


def run(query: str, context: str, answer: str) -> dict:
    """Evaluates a RAG response for answer relevance, context relevance, and groundedness."""
    return invoke_tool(
        "rag_evaluator_tool",
        {"query": query, "context": context, "answer": answer},
        caller="rag_reflection_agent",
    )

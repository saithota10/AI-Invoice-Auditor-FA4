"""Generation Agent – Generates contextual responses using LLM."""

from invoice_auditor.mcp_client import invoke_tool


def run(query: str, chunks: list[dict]) -> dict:
    """Generates a natural language answer from retrieved context."""
    return invoke_tool(
        "response_synthesizer_tool",
        {"query": query, "chunks": chunks},
        caller="rag_generation_agent",
    )

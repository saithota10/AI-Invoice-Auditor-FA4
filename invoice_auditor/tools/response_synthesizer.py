from invoice_auditor.config import RAG_MODEL
from invoice_auditor.llm import llm_complete
from invoice_auditor.prompts import RAG_GENERATION_PROMPT


def _fallback_answer(query: str, chunks: list[dict]) -> str:
    if not chunks:
        return "No indexed invoice context is available for this question."

    top_chunk = chunks[0]["text"].strip()
    return (
        f"No LLM provider is configured, so this is an extractive fallback answer for: {query}\n\n"
        f"Top matching context:\n{top_chunk[:800]}"
    )


def synthesize_response(query: str, chunks: list[dict]) -> dict:
    """Generates natural language answers from retrieved context and user query."""
    context = "\n\n---\n\n".join(c["text"] for c in chunks)

    try:
        answer = llm_complete(
            RAG_GENERATION_PROMPT.format(context=context, query=query),
            model=RAG_MODEL,
            trace_name="response_synthesizer",
        )
    except Exception:
        answer = _fallback_answer(query, chunks)

    return {
        "query": query,
        "answer": answer,
        "num_chunks_used": len(chunks),
        "source_docs": list({c.get("doc_id", "") for c in chunks}),
    }

from invoice_auditor.config import RAG_MODEL
from invoice_auditor.llm import llm_complete_json


def rerank_chunks(query: str, chunks: list[dict], top_k: int = 5) -> list[dict]:
    """Re-ranks retrieved chunks based on relevance to the query."""
    if not chunks:
        return []

    if len(chunks) <= top_k:
        return sorted(chunks, key=lambda c: c.get("score", 0), reverse=True)

    chunk_texts = "\n\n".join(
        f"[Chunk {i}]: {c['text'][:300]}" for i, c in enumerate(chunks)
    )

    prompt = f"""Given the query and retrieved text chunks, rank them by relevance.
Return a JSON object with "rankings": a list of objects with "index" (int) and "relevance" (float 0-1).

Query: {query}

Chunks:
{chunk_texts}"""

    try:
        result = llm_complete_json(prompt, model=RAG_MODEL, trace_name="chunk_ranker")
        rankings = result.get("rankings", [])
        rankings.sort(key=lambda r: r.get("relevance", 0), reverse=True)

        reranked: list[dict] = []
        for r in rankings[:top_k]:
            idx = r["index"]
            if 0 <= idx < len(chunks):
                chunk = chunks[idx].copy()
                chunk["rerank_score"] = r["relevance"]
                reranked.append(chunk)
        return reranked
    except Exception:
        return sorted(chunks, key=lambda c: c.get("score", 0), reverse=True)[:top_k]

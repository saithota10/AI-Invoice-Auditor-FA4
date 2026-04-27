from invoice_auditor.config import RAG_MODEL
from invoice_auditor.llm import llm_complete_json
from invoice_auditor.prompts import RAG_RELEVANCE_PROMPT


def evaluate_response(query: str, context: str, answer: str) -> dict:
    """Evaluates RAG response quality using answer relevance, context relevance, and groundedness."""
    try:
        result = llm_complete_json(
            RAG_RELEVANCE_PROMPT.format(query=query, context=context, answer=answer),
            model=RAG_MODEL,
            trace_name="rag_evaluator",
        )
        return {
            "answer_relevance": result.get("answer_relevance", 0.0),
            "context_relevance": result.get("context_relevance", 0.0),
            "groundedness": result.get("groundedness", 0.0),
            "explanation": result.get("explanation", ""),
            "passed": all(
                result.get(k, 0) >= 0.5
                for k in ("answer_relevance", "context_relevance", "groundedness")
            ),
        }
    except Exception as e:
        return {
            "answer_relevance": 0.0,
            "context_relevance": 0.0,
            "groundedness": 0.0,
            "explanation": f"Evaluation failed: {e}",
            "passed": False,
        }

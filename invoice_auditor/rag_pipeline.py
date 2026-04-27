"""Agentic RAG pipeline using LangGraph for question answering on invoices."""

import json
from pathlib import Path
from typing import Any

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from invoice_auditor.a2a import request_agent
from invoice_auditor.config import REPORTS_DIR
from invoice_auditor.models import RAGResponse
from invoice_auditor.observability import observe
from invoice_auditor.tools.insight_reporter import _build_report_index_text


class RAGState(BaseModel):
    query: str = ""
    raw_chunks: list[dict] = Field(default_factory=list)
    ranked_chunks: list[dict] = Field(default_factory=list)
    response: dict = Field(default_factory=dict)
    evaluation: dict = Field(default_factory=dict)
    final_answer: str = ""


def retrieve_node(state: RAGState) -> dict[str, Any]:
    with observe("workflow.rag.retrieve", kind="workflow", input={"query": state.query}) as span:
        chunks = request_agent(
            "rag_retrieval",
            {"query": state.query, "top_k": 10},
            sender="rag_pipeline",
        )
        span.record_output({"chunk_count": len(chunks)})
        return {"raw_chunks": chunks}


def augment_node(state: RAGState) -> dict[str, Any]:
    with observe("workflow.rag.augment", kind="workflow", input={"query": state.query}) as span:
        ranked = request_agent(
            "rag_augmentation",
            {"query": state.query, "chunks": state.raw_chunks, "top_k": 5},
            sender="rag_pipeline",
        )
        span.record_output({"ranked_chunk_count": len(ranked)})
        return {"ranked_chunks": ranked}


def generate_node(state: RAGState) -> dict[str, Any]:
    with observe("workflow.rag.generate", kind="workflow", input={"query": state.query}) as span:
        result = request_agent(
            "rag_generation",
            {"query": state.query, "chunks": state.ranked_chunks},
            sender="rag_pipeline",
        )
        span.record_output({"answer_length": len(result.get("answer", ""))})
        return {"response": result}


def reflect_node(state: RAGState) -> dict[str, Any]:
    with observe("workflow.rag.reflect", kind="workflow", input={"query": state.query}) as span:
        context = "\n\n".join(c["text"] for c in state.ranked_chunks)
        answer = state.response.get("answer", "")
        evaluation = request_agent(
            "rag_reflection",
            {"query": state.query, "context": context, "answer": answer},
            sender="rag_pipeline",
        )
        span.record_output(evaluation)
        return {"evaluation": evaluation, "final_answer": answer}


def build_rag_graph() -> StateGraph:
    graph = StateGraph(RAGState)

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("augment", augment_node)
    graph.add_node("generate", generate_node)
    graph.add_node("reflect", reflect_node)

    graph.set_entry_point("retrieve")
    graph.add_edge("retrieve", "augment")
    graph.add_edge("augment", "generate")
    graph.add_edge("generate", "reflect")
    graph.add_edge("reflect", END)

    return graph


def ask_question(query: str) -> RAGResponse:
    """Runs the full agentic RAG pipeline for a query."""
    with observe("workflow.rag_pipeline", kind="chain", input={"query": query}) as span:
        graph = build_rag_graph()
        app = graph.compile()

        final_state = app.invoke(RAGState(query=query))

        if isinstance(final_state, dict):
            state_data = final_state
        else:
            state_data = final_state.model_dump() if hasattr(final_state, "model_dump") else dict(final_state)

        evaluation = state_data.get("evaluation", {})
        ranked_chunks = state_data.get("ranked_chunks", [])
        response = RAGResponse(
            query=query,
            answer=state_data.get("final_answer", ""),
            source_chunks=[c.get("text", "") for c in ranked_chunks[:3]],
            relevance_score=evaluation.get("answer_relevance", 0.0),
            groundedness_score=evaluation.get("groundedness", 0.0),
            context_relevance_score=evaluation.get("context_relevance", 0.0),
        )
        span.record_output(response.model_dump())
        return response


def index_all_invoices() -> list[dict]:
    """Indexes all processed invoices for RAG retrieval."""
    with observe("workflow.rag_index_all", kind="chain", input={"mode": "index"}) as span:
        results: list[dict] = []
        invoices = request_agent("invoice_monitor", sender="rag_pipeline")

        for inv in invoices:
            try:
                extraction = request_agent(
                    "extractor",
                    {"file_path": inv["file"], "language": inv.get("language", "en")},
                    sender="rag_pipeline",
                )
                if not extraction.get("success"):
                    results.append({"error": extraction.get("error", "extraction failed"), "file": inv["file"]})
                    continue

                data = extraction["data"]
                raw_text = data.get("raw_text", "")
                if raw_text:
                    doc_id = data.get("invoice_number") or inv["filename"]
                    result = request_agent(
                        "rag_indexing",
                        {"text": raw_text, "doc_id": str(doc_id), "metadata": {"filename": inv["filename"]}},
                        sender="rag_pipeline",
                    )
                    results.append(result)
            except Exception as exc:
                results.append({"error": str(exc), "file": inv["file"]})

        for report_path in sorted(REPORTS_DIR.glob("*.json")):
            try:
                report_data = json.loads(Path(report_path).read_text())
                invoice_number = report_data.get("invoice_data", {}).get("invoice_number") or report_path.stem
                result = request_agent(
                    "rag_indexing",
                    {
                        "text": _build_report_index_text(report_data),
                        "doc_id": f"report_rebuild::{invoice_number}::{report_path.stem}",
                        "metadata": {
                            "source_type": "report_rebuild",
                            "invoice_number": invoice_number,
                            "status": report_data.get("status", ""),
                            "human_decision": report_data.get("human_decision", ""),
                        },
                    },
                    sender="rag_pipeline",
                )
                results.append(result)
            except Exception as exc:
                results.append({"error": str(exc), "file": str(report_path)})

        span.record_output({"indexed": sum(1 for result in results if result.get("indexed"))})
        return results

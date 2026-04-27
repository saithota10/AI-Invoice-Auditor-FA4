"""Shared MCP-style tool discovery and invocation for local agents and the MCP server."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Callable

from invoice_auditor.guardrails import guard_payload
from invoice_auditor.observability import observe


@dataclass(frozen=True)
class MCPToolSpec:
    name: str
    description: str
    handler: Callable[..., Any]


_TOOL_REGISTRY: dict[str, MCPToolSpec] = {}
_TOOLS_BOOTSTRAPPED = False


def register_tool(name: str, description: str, handler: Callable[..., Any]) -> None:
    _TOOL_REGISTRY[name] = MCPToolSpec(name=name, description=description, handler=handler)


def _bootstrap_tools() -> None:
    global _TOOLS_BOOTSTRAPPED
    if _TOOLS_BOOTSTRAPPED:
        return

    from invoice_auditor.tools.business_validator import validate_against_erp
    from invoice_auditor.tools.chunk_ranker import rerank_chunks
    from invoice_auditor.tools.data_completeness_checker import check_completeness
    from invoice_auditor.tools.data_harvester import harvest_data
    from invoice_auditor.tools.insight_reporter import generate_report, record_review_feedback
    from invoice_auditor.tools.invoice_watcher import watch_invoices
    from invoice_auditor.tools.lang_bridge import translate_text
    from invoice_auditor.tools.rag_evaluator import evaluate_response
    from invoice_auditor.tools.response_synthesizer import synthesize_response
    from invoice_auditor.tools.semantic_retriever import semantic_search
    from invoice_auditor.tools.vector_indexer import index_document

    register_tool(
        "invoice_watcher_tool",
        "Monitors a file system directory to detect and retrieve invoice files with metadata.",
        watch_invoices,
    )
    register_tool(
        "data_harvester_tool",
        "Extracts structured data from invoice files in PDF, DOCX, or image formats.",
        harvest_data,
    )
    register_tool(
        "lang_bridge_tool",
        "Translates invoice text from any language to English with confidence scoring.",
        translate_text,
    )
    register_tool(
        "data_completeness_checker_tool",
        "Validates invoice data completeness against configurable business rules.",
        check_completeness,
    )
    register_tool(
        "business_validation_tool",
        "Cross-verifies invoice data against ERP system records to find discrepancies.",
        validate_against_erp,
    )
    register_tool(
        "insight_reporter_tool",
        "Generates comprehensive audit reports with recommendations.",
        generate_report,
    )
    register_tool(
        "review_feedback_tool",
        "Records human review decisions against a generated report.",
        record_review_feedback,
    )
    register_tool(
        "vector_indexer_tool",
        "Indexes document text into FAISS vector store for semantic retrieval.",
        index_document,
    )
    register_tool(
        "semantic_retriever_tool",
        "Performs semantic similarity search on indexed invoice documents.",
        semantic_search,
    )
    register_tool(
        "chunk_ranker_tool",
        "Re-ranks retrieved chunks based on semantic relevance to the query.",
        rerank_chunks,
    )
    register_tool(
        "response_synthesizer_tool",
        "Generates natural language answers from retrieved context and user query.",
        synthesize_response,
    )
    register_tool(
        "rag_evaluator_tool",
        "Evaluates RAG response quality on relevance, context relevance, and groundedness.",
        evaluate_response,
    )
    _TOOLS_BOOTSTRAPPED = True


def list_tool_specs() -> list[MCPToolSpec]:
    _bootstrap_tools()
    return list(_TOOL_REGISTRY.values())


def discover_tools() -> list[dict[str, Any]]:
    _bootstrap_tools()
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "signature": str(inspect.signature(spec.handler)),
        }
        for spec in list_tool_specs()
    ]


def invoke_tool(
    name: str,
    arguments: dict[str, Any] | None = None,
    *,
    caller: str = "",
    enforce_output_guardrails: bool = False,
) -> Any:
    _bootstrap_tools()
    spec = _TOOL_REGISTRY.get(name)
    if spec is None:
        available = ", ".join(sorted(_TOOL_REGISTRY))
        raise KeyError(f"Unknown MCP tool '{name}'. Available tools: {available}")

    payload = arguments or {}
    safe_payload = guard_payload(
        payload,
        context=f"mcp:{name}:input",
        direction="input",
        enforce=True,
    )

    with observe(
        f"mcp.{name}",
        kind="tool",
        input=safe_payload,
        metadata={"caller": caller or "unknown", "tool_name": name},
    ) as span:
        result = spec.handler(**safe_payload)
        safe_result = guard_payload(
            result,
            context=f"mcp:{name}:output",
            direction="output",
            enforce=enforce_output_guardrails,
        )
        span.record_output(safe_result)
        return safe_result

"""LangGraph orchestrator for the invoice auditing pipeline."""

from typing import Any

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field

from invoice_auditor.a2a import request_agent
from invoice_auditor.observability import observe


class InvoiceState(BaseModel):
    invoices: list[dict] = Field(default_factory=list)
    current_index: int = 0
    extracted: dict = Field(default_factory=dict)
    translated: dict = Field(default_factory=dict)
    completeness_result: dict = Field(default_factory=dict)
    validation_result: dict = Field(default_factory=dict)
    report: dict = Field(default_factory=dict)
    reports: list[dict] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)


def monitor_node(state: InvoiceState) -> dict[str, Any]:
    with observe("workflow.audit.monitor", kind="workflow", input={"current_index": state.current_index}) as span:
        invoices = request_agent("invoice_monitor", sender="audit_orchestrator")
        span.record_output({"invoice_count": len(invoices)})
        return {"invoices": invoices}


def extract_node(state: InvoiceState) -> dict[str, Any]:
    with observe(
        "workflow.audit.extract",
        kind="workflow",
        input={"current_index": state.current_index},
    ) as span:
        if state.current_index >= len(state.invoices):
            result = {"errors": state.errors + ["No more invoices to process"]}
            span.record_output(result)
            return result

        inv = state.invoices[state.current_index]
        result = request_agent(
            "extractor",
            {"file_path": inv["file"], "language": inv.get("language", "en")},
            sender="audit_orchestrator",
        )

        if not result["success"]:
            failure = {"errors": state.errors + [f"Extraction failed: {result.get('error')}"]}
            span.record_output(failure)
            return failure

        success = {"extracted": result["data"]}
        span.record_output({"invoice_number": result["data"].get("invoice_number", "")})
        return success


def translate_node(state: InvoiceState) -> dict[str, Any]:
    with observe("workflow.audit.translate", kind="workflow") as span:
        lang = state.extracted.get("original_language", "en")
        if not lang:
            inv = state.invoices[state.current_index]
            lang = inv.get("language", "en")

        result = request_agent(
            "translation",
            {"invoice_data": state.extracted, "source_language": lang},
            sender="audit_orchestrator",
        )
        translated = {
            "translated": {
                "data": result["data"],
                "confidence": result["confidence"],
                "notes": result.get("notes", ""),
            }
        }
        span.record_output({"translated": result.get("translated", False), "confidence": result["confidence"]})
        return translated


def validate_data_node(state: InvoiceState) -> dict[str, Any]:
    with observe("workflow.audit.validate_data", kind="workflow") as span:
        invoice_data = state.translated.get("data", state.extracted)
        completeness_result = request_agent(
            "data_validation",
            {"invoice_data": invoice_data},
            sender="audit_orchestrator",
        )
        span.record_output(completeness_result)
        return {"completeness_result": completeness_result}


def validate_node(state: InvoiceState) -> dict[str, Any]:
    with observe("workflow.audit.validate_business", kind="workflow") as span:
        invoice_data = state.translated.get("data", state.extracted)
        confidence = state.translated.get("confidence", 1.0)
        result = request_agent(
            "business_validation",
            {
                "invoice_data": invoice_data,
                "translation_confidence": confidence,
                "completeness_result": state.completeness_result,
            },
            sender="audit_orchestrator",
        )
        span.record_output({"is_valid": result.get("is_valid"), "recommendation": result.get("recommendation")})
        return {"validation_result": result}


def report_node(state: InvoiceState) -> dict[str, Any]:
    with observe("workflow.audit.report", kind="workflow") as span:
        invoice_data = state.translated.get("data", state.extracted)
        inv_file = ""
        if state.current_index < len(state.invoices):
            inv_file = state.invoices[state.current_index].get("filename", "")

        result = request_agent(
            "reporting",
            {
                "invoice_data": invoice_data,
                "validation_result": state.validation_result,
                "invoice_file": inv_file,
                "completeness_result": state.completeness_result,
                "translation_notes": state.translated.get("notes", ""),
            },
            sender="audit_orchestrator",
        )
        span.record_output({"status": result.get("status"), "report_path": result.get("report_path", "")})
        return {"report": result, "reports": state.reports + [result]}


def index_node(state: InvoiceState) -> dict[str, Any]:
    with observe("workflow.audit.index", kind="workflow") as span:
        invoice_data = state.translated.get("data", state.extracted)
        raw_text = invoice_data.get("raw_text", "")
        doc_id = invoice_data.get("invoice_number", f"inv_{state.current_index}")

        if raw_text:
            result = request_agent(
                "rag_indexing",
                {"text": raw_text, "doc_id": doc_id, "metadata": {"invoice_number": doc_id}},
                sender="audit_orchestrator",
            )
            span.record_output(result)
        else:
            span.record_output({"indexed": False, "reason": "missing raw_text"})

        return {}


def advance_node(state: InvoiceState) -> dict[str, Any]:
    next_index = state.current_index + 1
    return {"current_index": next_index}


def should_continue(state: InvoiceState) -> str:
    if state.current_index + 1 < len(state.invoices):
        return "next"
    return "done"


def build_graph() -> StateGraph:
    graph = StateGraph(InvoiceState)

    graph.add_node("monitor", monitor_node)
    graph.add_node("extract", extract_node)
    graph.add_node("translate", translate_node)
    graph.add_node("validate_data", validate_data_node)
    graph.add_node("validate", validate_node)
    graph.add_node("report", report_node)
    graph.add_node("index", index_node)
    graph.add_node("advance", advance_node)

    graph.set_entry_point("monitor")
    graph.add_edge("monitor", "extract")
    graph.add_edge("extract", "translate")
    graph.add_edge("translate", "validate_data")
    graph.add_edge("validate_data", "validate")
    graph.add_edge("validate", "report")
    graph.add_edge("report", "index")
    graph.add_edge("index", "advance")

    graph.add_conditional_edges("advance", should_continue, {"next": "extract", "done": END})

    return graph


def run_pipeline() -> dict:
    """Executes the full invoice auditing pipeline."""
    with observe("workflow.invoice_audit_pipeline", kind="chain", input={"mode": "audit"}) as span:
        graph = build_graph()
        app = graph.compile()
        final_state = app.invoke(InvoiceState())

        if isinstance(final_state, dict):
            result = final_state
        else:
            result = final_state.model_dump() if hasattr(final_state, "model_dump") else dict(final_state)

        span.record_output(
            {
                "processed_reports": len(result.get("reports", [])),
                "errors": result.get("errors", []),
            }
        )
        return result

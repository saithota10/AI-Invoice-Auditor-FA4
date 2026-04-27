"""Streamlit UI for the AI Invoice Auditor."""

import json
from datetime import datetime, timezone
from pathlib import Path

import streamlit as st

from invoice_auditor.a2a import list_agents, request_agent
from invoice_auditor.config import INVOICES_DIR, REPORTS_DIR, load_validation_rules, save_validation_rules
from invoice_auditor.mcp_client import discover_tools, invoke_tool
from invoice_auditor.models import EmailMeta
from invoice_auditor.orchestrator import run_pipeline
from invoice_auditor.rag_pipeline import ask_question, index_all_invoices


def _load_report_files() -> list[Path]:
    return sorted(REPORTS_DIR.glob("*.json"), reverse=True)


def _load_report(path: Path) -> dict:
    return json.loads(path.read_text())


def _format_assets(report: dict) -> str:
    assets = report.get("report_assets", {})
    return "\n".join(f"{name}: {path}" for name, path in assets.items()) or "No assets recorded."


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _build_uploaded_meta(
    invoice_filename: str,
    *,
    sender: str,
    subject: str,
    received_timestamp: str,
    language: str,
    uploaded_meta_text: str = "",
) -> dict:
    payload: dict = {}

    if uploaded_meta_text.strip():
        payload = json.loads(uploaded_meta_text)
        if not isinstance(payload, dict):
            raise ValueError("Uploaded metadata file must contain a JSON object.")

    merged = {
        "sender": payload.get("sender") or sender or "uploaded@local",
        "subject": payload.get("subject") or subject or f"Uploaded invoice {invoice_filename}",
        "received_timestamp": payload.get("received_timestamp") or received_timestamp or _utc_now_iso(),
        "language": payload.get("language") or language or "en",
        "attachments": [invoice_filename],
    }
    return EmailMeta(**merged).model_dump()


def _save_uploaded_invoice_package(
    invoice_filename: str,
    invoice_bytes: bytes,
    meta_payload: dict,
) -> tuple[Path, Path]:
    INVOICES_DIR.mkdir(parents=True, exist_ok=True)

    invoice_path = INVOICES_DIR / invoice_filename
    invoice_path.write_bytes(invoice_bytes)

    meta_path = INVOICES_DIR / f"{Path(invoice_filename).stem}.meta.json"
    meta_path.write_text(json.dumps(meta_payload, indent=2))

    return invoice_path, meta_path


def _find_report_for_invoice(reports: list[dict], invoice_filename: str) -> dict | None:
    for report in reversed(reports):
        audit = report.get("audit", {})
        if audit.get("invoice_file") == invoice_filename:
            return audit
    return None


def _render_report_card(report: dict, title: str) -> None:
    invoice = report.get("invoice_data", {})
    validation = report.get("validation_result", {})
    completeness = report.get("completeness_result", {})

    with st.expander(title):
        col1, col2, col3 = st.columns(3)
        col1.metric("Invoice #", invoice.get("invoice_number", "N/A"))
        col2.metric("Vendor", invoice.get("vendor_name", "N/A"))
        col3.metric("Status", report.get("status", "unknown").upper())

        st.write(f"PO Number: `{invoice.get('po_number', 'N/A')}`")
        st.write(f"Recommendation: `{validation.get('recommendation', 'N/A')}`")
        st.write(f"Completeness Score: `{completeness.get('completeness_score', 0)}`")

        if validation.get("warnings"):
            st.warning("\n".join(validation["warnings"]))

        if validation.get("line_discrepancies"):
            st.json(validation["line_discrepancies"])

        st.code(_format_assets(report))


def render_upload_tab() -> None:
    st.header("Upload Invoice Package")
    st.write(
        "Upload an invoice file and either upload its metadata JSON or let the UI generate the metadata file "
        "for you. The package is saved into `data/incoming/` so it joins the same LangGraph -> A2A -> MCP flow "
        "as the sample invoices."
    )

    with st.form("upload-invoice-form"):
        invoice_file = st.file_uploader(
            "Invoice file",
            type=["pdf", "docx", "png", "jpg", "jpeg", "tiff", "bmp"],
            accept_multiple_files=False,
        )
        meta_file = st.file_uploader(
            "Metadata JSON (optional)",
            type=["json"],
            accept_multiple_files=False,
        )

        col1, col2 = st.columns(2)
        sender = col1.text_input("Sender", value="uploaded@local")
        language = col2.text_input("Language", value="en")

        subject = st.text_input("Subject", value="")
        received_timestamp = st.text_input("Received Timestamp", value=_utc_now_iso())
        run_after_upload = st.checkbox("Run workflow immediately after upload", value=True)

        submit_upload = st.form_submit_button("Save Upload")

    if not submit_upload:
        return

    if invoice_file is None:
        st.error("Upload an invoice file first.")
        return

    try:
        uploaded_meta_text = meta_file.getvalue().decode("utf-8") if meta_file is not None else ""
        meta_payload = _build_uploaded_meta(
            invoice_file.name,
            sender=sender,
            subject=subject,
            received_timestamp=received_timestamp,
            language=language,
            uploaded_meta_text=uploaded_meta_text,
        )
        invoice_path, meta_path = _save_uploaded_invoice_package(
            invoice_file.name,
            invoice_file.getvalue(),
            meta_payload,
        )
    except Exception as exc:
        st.error(f"Upload failed: {exc}")
        return

    st.success(f"Saved invoice to `{invoice_path}` and metadata to `{meta_path}`.")
    with st.expander("Saved Metadata"):
        st.json(meta_payload)

    if not run_after_upload:
        st.info("The package is ready. Open the Audit tab and run the workflow when you want.")
        return

    with st.spinner("Running workflow for uploaded invoices..."):
        try:
            result = run_pipeline()
        except Exception as exc:
            st.error(f"Workflow failed after upload: {exc}")
            return

    st.session_state["last_audit_result"] = result
    reports = result.get("reports", [])
    uploaded_report = _find_report_for_invoice(reports, invoice_file.name)

    if uploaded_report is None:
        st.warning(
            "The workflow completed, but the uploaded invoice was not found in the returned report set. "
            "Check the Audit tab for details."
        )
        return

    _render_report_card(uploaded_report, f"{invoice_file.name} Workflow Result")
    status = uploaded_report.get("status", "unknown")

    if status != "approved":
        st.warning(
            "This invoice is not approved yet. Open the Review tab, save a human decision, "
            "then use the Q&A tab to ask questions about the report or the invoice."
        )
    else:
        st.success(
            "The invoice was approved and a report was generated. You can now use the Reports and Q&A tabs."
        )


def render_dashboard() -> None:
    st.header("Support Queue")
    invoices = request_agent("invoice_monitor", sender="streamlit_ui")
    reports = [_load_report(path) for path in _load_report_files()]
    tools = discover_tools()
    agents = list_agents()

    status_counts = {
        "approved": sum(1 for report in reports if report.get("status") == "approved"),
        "needs_review": sum(1 for report in reports if report.get("status") == "needs_review"),
        "rejected": sum(1 for report in reports if report.get("status") == "rejected"),
    }

    col1, col2, col3, col4, col5, col6 = st.columns(6)
    col1.metric("Discovered Invoices", len(invoices))
    col2.metric("Generated Reports", len(reports))
    col3.metric("Needs Review", status_counts["needs_review"])
    col4.metric("Rejected", status_counts["rejected"])
    col5.metric("A2A Agents", len(agents))
    col6.metric("MCP Tools", len(tools))

    st.subheader("Inbox / File Queue")
    st.dataframe(invoices, width="stretch")


def render_audit_tab() -> None:
    st.header("Automated Invoice Processing")
    st.write(
        "Run the full pipeline: monitor -> extract -> translate -> validate -> report -> index. "
        "The processor reads invoices from `data/incoming/`."
    )

    if st.button("Run Audit Pipeline", type="primary"):
        with st.spinner("Processing invoices..."):
            try:
                result = run_pipeline()
                st.session_state["last_audit_result"] = result
            except Exception as exc:
                st.error(f"Pipeline error: {exc}")
                return

    result = st.session_state.get("last_audit_result", {})
    reports = result.get("reports", [])
    errors = result.get("errors", [])

    if reports:
        st.success(f"Processed {len(reports)} invoice(s)")
        for index, report in enumerate(reports, start=1):
            audit = report.get("audit", {})
            _render_report_card(audit, f"Processed Invoice {index}")

    for error in errors:
        st.warning(error)


def render_review_tab() -> None:
    st.header("Human Review")

    st.subheader("Dynamic Validation Rules")
    current_rules = load_validation_rules()
    with st.form("validation-rules-form"):
        updated_rules = {
            key: st.checkbox(key.replace("_", " ").title(), value=value)
            for key, value in current_rules.items()
        }
        save_rules = st.form_submit_button("Save Validation Rules")

    if save_rules:
        save_validation_rules(updated_rules)
        st.success("Validation rules updated.")

    st.subheader("Review Queue")
    report_files = _load_report_files()
    if not report_files:
        st.info("No generated reports available yet. Run the audit pipeline first.")
        return

    selected_path = st.selectbox(
        "Select a report",
        report_files,
        format_func=lambda path: path.stem,
    )
    report_data = _load_report(selected_path)
    invoice = report_data.get("invoice_data", {})
    validation = report_data.get("validation_result", {})

    _render_report_card(report_data, f"{invoice.get('invoice_number', selected_path.stem)} Details")

    st.write("Translation Notes")
    st.write(report_data.get("translation_notes", "None"))

    st.write("Review History")
    if report_data.get("review_history"):
        st.json(report_data["review_history"])
    else:
        st.info("No human review recorded yet.")

    with st.form("review-form"):
        reviewer = st.text_input("Reviewer", value="support-agent")
        decision = st.selectbox("Decision", ["review", "approve", "reject"])
        notes = st.text_area("Notes")
        submit_review = st.form_submit_button("Save Review Decision")

    if submit_review:
        updated_report = invoke_tool(
            "review_feedback_tool",
            {
                "report_json_path": str(selected_path),
                "decision": decision,
                "reviewer": reviewer,
                "notes": notes,
            },
            caller="streamlit_ui",
        )
        st.success(f"Saved review decision: {decision}")
        st.json(updated_report.get("review_history", []))
        st.write(f"Current Status: `{updated_report.get('status', 'unknown')}`")
        st.write(f"Automated Recommendation: `{validation.get('recommendation', 'N/A')}`")


def render_rag_tab() -> None:
    st.header("Invoice Q&A")

    if st.button("Index All Invoices"):
        with st.spinner("Indexing invoices into vector store..."):
            results = index_all_invoices()
            indexed = sum(1 for result in results if result.get("indexed"))
            st.success(f"Indexed {indexed} document(s)")
            failures = [result for result in results if result.get("error")]
            if failures:
                st.warning(f"{len(failures)} document(s) could not be indexed.")

    query = st.text_input("Ask a question about the invoices:")
    if not query:
        return

    with st.spinner("Searching and generating answer..."):
        try:
            rag_result = ask_question(query)
        except Exception as exc:
            st.error(f"RAG error: {exc}")
            return

    st.subheader("Answer")
    st.write(rag_result.answer)

    col1, col2, col3 = st.columns(3)
    col1.metric("Relevance", f"{rag_result.relevance_score:.2f}")
    col2.metric("Groundedness", f"{rag_result.groundedness_score:.2f}")
    col3.metric("Context Relevance", f"{rag_result.context_relevance_score:.2f}")

    if rag_result.source_chunks:
        with st.expander("Source Chunks"):
            for index, chunk in enumerate(rag_result.source_chunks, start=1):
                st.text(f"[Chunk {index}]\n{chunk[:700]}")


def render_reports_tab() -> None:
    st.header("Generated Reports")
    report_files = _load_report_files()

    if not report_files:
        st.info("No reports generated yet. Run the audit pipeline first.")
        return

    for path in report_files:
        report = _load_report(path)
        invoice = report.get("invoice_data", {})
        title = f"{invoice.get('invoice_number', path.stem)} - {report.get('status', 'unknown').upper()}"
        _render_report_card(report, title)

        markdown_path = Path(report.get("report_assets", {}).get("markdown", ""))
        if markdown_path.exists():
            st.markdown(markdown_path.read_text())


def main() -> None:
    st.set_page_config(page_title="AI Invoice Auditor", page_icon="📄", layout="wide")
    st.title("AI Invoice Auditor")

    tab_dashboard, tab_upload, tab_audit, tab_review, tab_rag, tab_reports = st.tabs(
        ["Dashboard", "Upload", "Audit", "Review", "Q&A (RAG)", "Reports"]
    )

    with tab_dashboard:
        render_dashboard()

    with tab_upload:
        render_upload_tab()

    with tab_audit:
        render_audit_tab()

    with tab_review:
        render_review_tab()

    with tab_rag:
        render_rag_tab()

    with tab_reports:
        render_reports_tab()


if __name__ == "__main__":
    main()

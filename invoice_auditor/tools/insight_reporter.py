import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import fitz

from invoice_auditor.config import REPORTS_DIR
from invoice_auditor.llm import llm_complete, llm_enabled
from invoice_auditor.models import AuditReport, InvoiceData, ValidationResult
from invoice_auditor.prompts import VALIDATION_REPORT_PROMPT


def _build_markdown(
    invoice: InvoiceData,
    validation: ValidationResult,
    completeness_result: dict,
    translation_notes: str,
) -> str:
    discrepancy_lines = (
        "\n".join(
            f"- `{item.field}`: invoice={item.invoice_value}, erp={item.erp_value}, severity={item.severity}"
            for item in validation.line_discrepancies
        )
        or "- None"
    )
    missing_required = ", ".join(completeness_result.get("missing_required", [])) or "None"
    missing_optional = ", ".join(completeness_result.get("missing_optional", [])) or "None"
    warnings = "\n".join(f"- {warning}" for warning in validation.warnings) or "- None"

    return f"""# Invoice Audit Report

## Invoice Summary
- Invoice Number: {invoice.invoice_number or "N/A"}
- Invoice Date: {invoice.invoice_date or "N/A"}
- Vendor: {invoice.vendor_name or "N/A"}
- PO Number: {invoice.po_number or "N/A"}
- Currency: {invoice.currency or "N/A"}
- Total Amount: {invoice.total_amount}
- Automated Status: {validation.recommendation or "N/A"}

## Completeness
- Completeness Score: {completeness_result.get("completeness_score", 0)}
- Missing Required Fields: {missing_required}
- Missing Optional Fields: {missing_optional}

## Discrepancies
{discrepancy_lines}

## Warnings
{warnings}

## Translation
- Confidence: {validation.translation_confidence:.2f}
- Notes: {translation_notes or "None"}

## Recommendation
{validation.recommendation or "REVIEW"}
"""


def _build_html(
    invoice: InvoiceData,
    validation: ValidationResult,
    completeness_result: dict,
    translation_notes: str,
    markdown_report: str,
) -> str:
    discrepancy_rows = "".join(
        f"<tr><td>{item.field}</td><td>{item.invoice_value}</td><td>{item.erp_value}</td><td>{item.severity}</td></tr>"
        for item in validation.line_discrepancies
    )
    if not discrepancy_rows:
        discrepancy_rows = "<tr><td colspan='4'>None</td></tr>"

    warning_rows = "".join(f"<li>{warning}</li>" for warning in validation.warnings) or "<li>None</li>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <title>Invoice Audit Report</title>
  <style>
    body {{ font-family: Arial, sans-serif; margin: 2rem; color: #1f2937; }}
    h1, h2 {{ color: #0f172a; }}
    table {{ border-collapse: collapse; width: 100%; margin-bottom: 1rem; }}
    th, td {{ border: 1px solid #cbd5e1; padding: 0.5rem; text-align: left; }}
    th {{ background: #e2e8f0; }}
    .meta {{ display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 0.5rem 1rem; margin-bottom: 1rem; }}
    .card {{ background: #f8fafc; border: 1px solid #cbd5e1; padding: 1rem; border-radius: 8px; margin-bottom: 1rem; }}
    pre {{ white-space: pre-wrap; background: #f8fafc; border: 1px solid #cbd5e1; padding: 1rem; }}
  </style>
</head>
<body>
  <h1>Invoice Audit Report</h1>
  <div class="card meta">
    <div><strong>Invoice Number:</strong> {invoice.invoice_number or "N/A"}</div>
    <div><strong>Invoice Date:</strong> {invoice.invoice_date or "N/A"}</div>
    <div><strong>Vendor:</strong> {invoice.vendor_name or "N/A"}</div>
    <div><strong>PO Number:</strong> {invoice.po_number or "N/A"}</div>
    <div><strong>Currency:</strong> {invoice.currency or "N/A"}</div>
    <div><strong>Total Amount:</strong> {invoice.total_amount}</div>
    <div><strong>Status:</strong> {validation.recommendation or "N/A"}</div>
    <div><strong>Translation Confidence:</strong> {validation.translation_confidence:.2f}</div>
  </div>
  <h2>Completeness</h2>
  <div class="card">
    <p><strong>Score:</strong> {completeness_result.get("completeness_score", 0)}</p>
    <p><strong>Missing Required:</strong> {", ".join(completeness_result.get("missing_required", [])) or "None"}</p>
    <p><strong>Missing Optional:</strong> {", ".join(completeness_result.get("missing_optional", [])) or "None"}</p>
  </div>
  <h2>Discrepancies</h2>
  <table>
    <thead>
      <tr><th>Field</th><th>Invoice Value</th><th>ERP Value</th><th>Severity</th></tr>
    </thead>
    <tbody>{discrepancy_rows}</tbody>
  </table>
  <h2>Warnings</h2>
  <ul>{warning_rows}</ul>
  <h2>Translation Notes</h2>
  <div class="card">{translation_notes or "None"}</div>
  <h2>Markdown Copy</h2>
  <pre>{markdown_report}</pre>
</body>
</html>"""


def _write_csv(path: Path, invoice: InvoiceData, validation: ValidationResult, completeness_result: dict) -> None:
    fieldnames = [
        "invoice_number",
        "invoice_date",
        "vendor_name",
        "po_number",
        "currency",
        "total_amount",
        "status",
        "recommendation",
        "translation_confidence",
        "completeness_score",
        "missing_required",
        "warnings",
        "discrepancy_field",
        "invoice_value",
        "erp_value",
        "severity",
    ]

    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()

        base_row = {
            "invoice_number": invoice.invoice_number,
            "invoice_date": invoice.invoice_date,
            "vendor_name": invoice.vendor_name,
            "po_number": invoice.po_number,
            "currency": invoice.currency,
            "total_amount": invoice.total_amount,
            "status": "valid" if validation.is_valid else "invalid",
            "recommendation": validation.recommendation,
            "translation_confidence": validation.translation_confidence,
            "completeness_score": completeness_result.get("completeness_score", 0),
            "missing_required": "|".join(completeness_result.get("missing_required", [])),
            "warnings": "|".join(validation.warnings),
        }

        if validation.line_discrepancies:
            for discrepancy in validation.line_discrepancies:
                writer.writerow(
                    {
                        **base_row,
                        "discrepancy_field": discrepancy.field,
                        "invoice_value": discrepancy.invoice_value,
                        "erp_value": discrepancy.erp_value,
                        "severity": discrepancy.severity,
                    }
                )
        else:
            writer.writerow(base_row)


def _write_pdf(path: Path, markdown_report: str) -> None:
    doc = fitz.open()
    lines = markdown_report.splitlines()

    for start in range(0, len(lines), 40):
        page = doc.new_page()
        page.insert_textbox(
            fitz.Rect(36, 36, 560, 806),
            "\n".join(lines[start : start + 40]),
            fontsize=10,
            fontname="courier",
        )

    doc.save(path)
    doc.close()


def _generate_markdown(
    invoice: InvoiceData,
    validation: ValidationResult,
    completeness_result: dict,
    translation_notes: str,
) -> str:
    if llm_enabled():
        try:
            return llm_complete(
                VALIDATION_REPORT_PROMPT.format(
                    invoice_data=json.dumps(invoice.model_dump(), indent=2),
                    validation_results=json.dumps(validation.model_dump(), indent=2),
                ),
                trace_name="insight_reporter",
            )
        except Exception:
            pass

    return _build_markdown(invoice, validation, completeness_result, translation_notes)


def _build_report_index_text(report_data: dict[str, Any]) -> str:
    invoice = report_data.get("invoice_data", {})
    validation = report_data.get("validation_result", {})
    completeness = report_data.get("completeness_result", {})
    review_history = report_data.get("review_history", [])

    discrepancy_lines = "\n".join(
        f"- {item.get('field', '')}: invoice={item.get('invoice_value', '')}, "
        f"erp={item.get('erp_value', '')}, severity={item.get('severity', '')}"
        for item in validation.get("line_discrepancies", [])
    ) or "- None"
    warning_lines = "\n".join(f"- {warning}" for warning in validation.get("warnings", [])) or "- None"
    review_lines = "\n".join(
        f"- decision={entry.get('decision', '')}; reviewer={entry.get('reviewer', '')}; "
        f"notes={entry.get('notes', '')}; timestamp={entry.get('timestamp', '')}"
        for entry in review_history
    ) or "- None"

    return f"""Invoice Report Knowledge Record
Invoice Number: {invoice.get("invoice_number", "")}
Invoice File: {report_data.get("invoice_file", "")}
Vendor: {invoice.get("vendor_name", "")}
PO Number: {invoice.get("po_number", "")}
Invoice Date: {invoice.get("invoice_date", "")}
Total Amount: {invoice.get("total_amount", "")}
Current Status: {report_data.get("status", "")}
Automated Recommendation: {validation.get("recommendation", "")}
Manual Human Decision: {report_data.get("human_decision", "") or "none"}
Translation Notes: {report_data.get("translation_notes", "") or "none"}
Completeness Score: {completeness.get("completeness_score", "")}
Missing Required Fields: {", ".join(completeness.get("missing_required", [])) or "None"}
Warnings:
{warning_lines}
Discrepancies:
{discrepancy_lines}
Review History:
{review_lines}
"""


def _index_report_record(
    report_data: dict[str, Any],
    *,
    suffix: str,
    source_type: str,
) -> None:
    report_text = _build_report_index_text(report_data)
    invoice_number = report_data.get("invoice_data", {}).get("invoice_number") or "unknown"
    generated_at = report_data.get("generated_at") or datetime.now(timezone.utc).isoformat()
    doc_id = f"{source_type}::{invoice_number}::{suffix}"

    try:
        from invoice_auditor.mcp_client import invoke_tool

        invoke_tool(
            "vector_indexer_tool",
            {
                "text": report_text,
                "doc_id": doc_id,
                "metadata": {
                    "source_type": source_type,
                    "invoice_number": invoice_number,
                    "status": report_data.get("status", ""),
                    "human_decision": report_data.get("human_decision", ""),
                    "generated_at": generated_at,
                },
            },
            caller="insight_reporter",
        )
    except Exception:
        # Report generation/review should still succeed even if indexing is unavailable.
        pass


def generate_report(
    invoice_data: dict,
    validation_result: dict,
    invoice_file: str = "",
    completeness_result: dict | None = None,
    translation_notes: str = "",
) -> dict:
    """Generates a comprehensive audit report with recommendations."""
    invoice = InvoiceData(**invoice_data)
    validation = ValidationResult(**validation_result)
    completeness = completeness_result or {}

    report_md = _generate_markdown(invoice, validation, completeness, translation_notes)
    report_html = _build_html(invoice, validation, completeness, translation_notes, report_md)

    has_critical = any(d.severity == "high" for d in validation.line_discrepancies) or not validation.is_valid

    if has_critical:
        status = "rejected"
    elif validation.line_discrepancies or validation.warnings:
        status = "needs_review"
    else:
        status = "approved"

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    generated_at = datetime.now(timezone.utc).isoformat()
    filename = f"report_{invoice.invoice_number or 'unknown'}_{timestamp}"

    md_path = REPORTS_DIR / f"{filename}.md"
    json_path = REPORTS_DIR / f"{filename}.json"
    html_path = REPORTS_DIR / f"{filename}.html"
    csv_path = REPORTS_DIR / f"{filename}.csv"
    pdf_path = REPORTS_DIR / f"{filename}.pdf"

    md_path.write_text(report_md)
    html_path.write_text(report_html)
    _write_csv(csv_path, invoice, validation, completeness)
    _write_pdf(pdf_path, report_md)

    assets = {
        "markdown": str(md_path),
        "json": str(json_path),
        "html": str(html_path),
        "csv": str(csv_path),
        "pdf": str(pdf_path),
    }

    audit = AuditReport(
        invoice_file=invoice_file,
        invoice_data=invoice,
        validation_result=validation,
        status=status,
        completeness_result=completeness,
        translation_notes=translation_notes,
        generated_at=generated_at,
        report_assets=assets,
    )

    audit_dict = audit.model_dump()
    json_path.write_text(json.dumps(audit_dict, indent=2))
    _index_report_record(audit_dict, suffix=timestamp, source_type="audit_report")

    return {
        "status": status,
        "report_markdown": report_md,
        "report_path": str(md_path),
        "json_path": str(json_path),
        "html_path": str(html_path),
        "csv_path": str(csv_path),
        "pdf_path": str(pdf_path),
        "assets": assets,
        "audit": audit.model_dump(),
    }


def record_review_feedback(
    report_json_path: str,
    decision: str,
    reviewer: str,
    notes: str,
) -> dict:
    path = Path(report_json_path)
    report_data = json.loads(path.read_text())

    review_entry = {
        "decision": decision,
        "reviewer": reviewer or "support-agent",
        "notes": notes,
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }

    review_history = report_data.get("review_history", [])
    review_history.append(review_entry)

    decision_to_status = {
        "approve": "approved",
        "reject": "rejected",
        "review": "needs_review",
    }

    report_data["review_history"] = review_history
    report_data["human_decision"] = decision
    report_data["status"] = decision_to_status.get(decision, report_data.get("status", "needs_review"))

    path.write_text(json.dumps(report_data, indent=2))
    review_timestamp = review_entry["timestamp"].replace(":", "-")
    _index_report_record(report_data, suffix=review_timestamp, source_type="manual_review")
    return report_data

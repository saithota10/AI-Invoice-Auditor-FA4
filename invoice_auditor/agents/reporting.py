"""Reporting Agent – Generates detailed audit reports."""

from invoice_auditor.mcp_client import invoke_tool


def run(
    invoice_data: dict,
    validation_result: dict,
    invoice_file: str = "",
    completeness_result: dict | None = None,
    translation_notes: str = "",
) -> dict:
    """Generates a comprehensive audit report for a processed invoice."""
    return invoke_tool(
        "insight_reporter_tool",
        {
            "invoice_data": invoice_data,
            "validation_result": validation_result,
            "invoice_file": invoice_file,
            "completeness_result": completeness_result,
            "translation_notes": translation_notes,
        },
        caller="reporting_agent",
    )

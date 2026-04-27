"""Invoice Data Validation Agent – Validates completeness based on business rules."""

from invoice_auditor.mcp_client import invoke_tool


def run(invoice_data: dict, rules: dict[str, bool] | None = None) -> dict:
    """Validates that all required invoice fields are present."""
    return invoke_tool(
        "data_completeness_checker_tool",
        {"invoice_data": invoice_data, "rules": rules},
        caller="data_validation_agent",
    )

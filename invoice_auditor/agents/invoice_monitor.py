"""Invoice Monitor Agent – Watches for new invoice files in the file system."""

from invoice_auditor.mcp_client import invoke_tool


def run(invoices_dir: str = "") -> list[dict]:
    """Scans the invoice directory and returns metadata for each discovered invoice."""
    return invoke_tool(
        "invoice_watcher_tool",
        {"invoices_dir": invoices_dir},
        caller="invoice_monitor_agent",
    )

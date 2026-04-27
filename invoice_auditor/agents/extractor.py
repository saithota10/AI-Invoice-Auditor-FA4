"""Extractor Agent – Extracts structured data from invoice files of any format."""

from invoice_auditor.mcp_client import invoke_tool
from invoice_auditor.models import InvoiceData


def run(file_path: str, language: str = "en") -> dict:
    """Extracts invoice data from a file and returns structured output."""
    raw_data = invoke_tool(
        "data_harvester_tool",
        {"file_path": file_path},
        caller="extractor_agent",
    )
    if "error" in raw_data:
        return {"success": False, "error": raw_data["error"], "data": {}}

    raw_data.setdefault("original_language", language)
    raw_data.pop("source_format", None)
    raw_text = raw_data.pop("raw_text", "")

    line_items = raw_data.get("line_items", [])
    cleaned_items = []
    for item in line_items:
        if isinstance(item, dict):
            cleaned_items.append(
                {
                    "item_code": str(item.get("item_code", "")),
                    "description": str(item.get("description", "")),
                    "qty": float(item.get("qty") or item.get("quantity") or 0),
                    "unit_price": float(item.get("unit_price") or 0),
                    "amount": float(item.get("amount") or item.get("total") or 0),
                    "currency": str(item.get("currency", raw_data.get("currency", ""))),
                }
            )
    raw_data["line_items"] = cleaned_items

    safe_fields = {}
    for field in InvoiceData.model_fields:
        if field in raw_data:
            safe_fields[field] = raw_data[field]

    invoice = InvoiceData(**safe_fields, raw_text=raw_text)

    return {"success": True, "data": invoice.model_dump()}

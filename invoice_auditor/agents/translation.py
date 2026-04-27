"""Translation Agent – Translates extracted invoice data to English."""

from invoice_auditor.mcp_client import invoke_tool
from invoice_auditor.models import InvoiceData


def _translate_value(value: str, source_language: str) -> tuple[str, float, str]:
    if not value.strip():
        return value, 1.0, ""

    result = invoke_tool(
        "lang_bridge_tool",
        {"text": value, "source_language": source_language},
        caller="translation_agent",
    )
    return result["translated_text"], result["confidence"], result.get("notes", "")


def run(invoice_data: dict, source_language: str) -> dict:
    """Translates invoice data fields from source language to English."""
    if source_language.lower() in ("en", "english"):
        return {
            "data": invoice_data,
            "translated": False,
            "confidence": 1.0,
        }

    invoice = InvoiceData(**invoice_data)
    notes: list[str] = []
    confidences: list[float] = []

    invoice.vendor_name, confidence, note = _translate_value(invoice.vendor_name, source_language)
    confidences.append(confidence)
    if note:
        notes.append(note)

    invoice.billing_address, confidence, note = _translate_value(invoice.billing_address, source_language)
    confidences.append(confidence)
    if note:
        notes.append(note)

    for item in invoice.line_items:
        item.description, confidence, note = _translate_value(item.description, source_language)
        confidences.append(confidence)
        if note:
            notes.append(note)

    invoice.original_language = source_language

    return {
        "data": invoice.model_dump(),
        "translated": True,
        "confidence": round(sum(confidences) / len(confidences), 2) if confidences else 1.0,
        "notes": "; ".join(dict.fromkeys(note for note in notes if note)),
    }

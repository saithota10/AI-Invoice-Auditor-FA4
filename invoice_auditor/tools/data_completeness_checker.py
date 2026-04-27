from invoice_auditor.config import load_validation_rules
from invoice_auditor.models import InvoiceData


def check_completeness(invoice_data: dict, rules: dict[str, bool] | None = None) -> dict:
    """Validates invoice data for completeness based on configurable rules."""
    active_rules = rules or load_validation_rules()
    invoice = InvoiceData(**invoice_data)
    missing_required: list[str] = []
    missing_optional: list[str] = []
    present_fields: list[str] = []

    field_checks = {
        "invoice_number": invoice.invoice_number,
        "invoice_date": invoice.invoice_date,
        "vendor_name": invoice.vendor_name,
        "po_number": invoice.po_number,
        "total_amount": invoice.total_amount,
        "currency": invoice.currency,
        "tax_amount": invoice.tax_amount,
        "due_date": invoice.due_date,
        "billing_address": invoice.billing_address,
        "line_items": len(invoice.line_items) > 0,
    }

    for field, is_required in active_rules.items():
        value = field_checks.get(field)
        has_value = bool(value) if not isinstance(value, (int, float)) else value != 0

        if has_value:
            present_fields.append(field)
        elif is_required:
            missing_required.append(field)
        else:
            missing_optional.append(field)

    is_complete = len(missing_required) == 0
    completeness_score = len(present_fields) / max(len(active_rules), 1)

    return {
        "is_complete": is_complete,
        "completeness_score": round(completeness_score, 2),
        "missing_required": missing_required,
        "missing_optional": missing_optional,
        "present_fields": present_fields,
    }

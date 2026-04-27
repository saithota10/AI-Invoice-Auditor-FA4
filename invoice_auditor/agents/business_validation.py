"""Business Validation Agent – Validates invoice data against ERP records."""

from invoice_auditor.mcp_client import invoke_tool
from invoice_auditor.models import LineDiscrepancy, ValidationResult


def run(
    invoice_data: dict,
    translation_confidence: float = 1.0,
    completeness_result: dict | None = None,
) -> dict:
    """Validates invoice against ERP data and produces a combined validation result."""
    completeness = completeness_result or invoke_tool(
        "data_completeness_checker_tool",
        {"invoice_data": invoice_data},
        caller="business_validation_agent",
    )
    erp_result = invoke_tool(
        "business_validation_tool",
        {"invoice_data": invoice_data},
        caller="business_validation_agent",
    )

    discrepancies = [LineDiscrepancy(**d) for d in erp_result.get("discrepancies", [])]
    warnings = erp_result.get("warnings", [])

    if not erp_result.get("vendor_match") and erp_result.get("po_found"):
        warnings.append(
            f"Vendor name mismatch: invoice='{erp_result.get('vendor_invoice')}' "
            f"vs ERP='{erp_result.get('vendor_erp')}'"
        )

    is_valid = (
        completeness["is_complete"]
        and erp_result.get("po_found", False)
        and len(discrepancies) == 0
    )

    if is_valid and not warnings:
        recommendation = "APPROVE"
    elif discrepancies:
        recommendation = "REJECT - Discrepancies found"
    else:
        recommendation = "REVIEW - Warnings present"

    validation = ValidationResult(
        po_number=invoice_data.get("po_number", ""),
        is_valid=is_valid,
        missing_fields=completeness.get("missing_required", []),
        line_discrepancies=discrepancies,
        warnings=warnings,
        translation_confidence=translation_confidence,
        recommendation=recommendation,
    )

    return validation.model_dump()

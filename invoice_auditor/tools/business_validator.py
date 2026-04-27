import json

from invoice_auditor.config import ERP_DIR
from invoice_auditor.models import InvoiceData, LineDiscrepancy, PurchaseOrder, Vendor


def _load_erp_data() -> tuple[list[PurchaseOrder], list[Vendor]]:
    with open(ERP_DIR / "PO Records.json") as f:
        pos = [PurchaseOrder(**po) for po in json.load(f)]
    with open(ERP_DIR / "vendors.json") as f:
        vendors = [Vendor(**v) for v in json.load(f)]
    return pos, vendors


def validate_against_erp(invoice_data: dict) -> dict:
    """Cross-verifies invoice data against ERP system records."""
    invoice = InvoiceData(**invoice_data)
    pos, vendors = _load_erp_data()

    po_match = next((po for po in pos if po.po_number == invoice.po_number), None)
    if not po_match:
        return {
            "po_found": False,
            "vendor_match": False,
            "discrepancies": [],
            "warnings": [f"PO {invoice.po_number} not found in ERP system"],
        }

    vendor_match = next((v for v in vendors if v.vendor_id == po_match.vendor_id), None)
    vendor_name_match = False
    if vendor_match and invoice.vendor_name:
        vendor_name_match = (
            vendor_match.vendor_name.lower() in invoice.vendor_name.lower()
            or invoice.vendor_name.lower() in vendor_match.vendor_name.lower()
        )

    discrepancies: list[dict] = []
    warnings: list[str] = []

    for inv_item in invoice.line_items:
        erp_item = next(
            (e for e in po_match.line_items if e.item_code == inv_item.item_code),
            None,
        )

        if not erp_item:
            erp_item = next(
                (
                    e
                    for e in po_match.line_items
                    if e.description.lower() in inv_item.description.lower()
                    or inv_item.description.lower() in e.description.lower()
                ),
                None,
            )

        if not erp_item:
            warnings.append(f"Invoice item '{inv_item.description}' not found in PO")
            continue

        if inv_item.qty and inv_item.qty != erp_item.qty:
            discrepancies.append(
                LineDiscrepancy(
                    field=f"qty ({erp_item.item_code})",
                    invoice_value=str(inv_item.qty),
                    erp_value=str(erp_item.qty),
                    severity="high",
                ).model_dump()
            )

        if inv_item.unit_price and inv_item.unit_price != erp_item.unit_price:
            discrepancies.append(
                LineDiscrepancy(
                    field=f"unit_price ({erp_item.item_code})",
                    invoice_value=str(inv_item.unit_price),
                    erp_value=str(erp_item.unit_price),
                    severity="high",
                ).model_dump()
            )

    erp_total = sum(item.qty * item.unit_price for item in po_match.line_items)
    if invoice.total_amount and abs(invoice.total_amount - erp_total) > 0.01:
        invoice_pre_tax = invoice.total_amount - invoice.tax_amount
        if abs(invoice_pre_tax - erp_total) > 0.01:
            discrepancies.append(
                LineDiscrepancy(
                    field="total_amount",
                    invoice_value=str(invoice.total_amount),
                    erp_value=str(erp_total),
                    severity="high",
                ).model_dump()
            )

    return {
        "po_found": True,
        "po_number": po_match.po_number,
        "vendor_match": vendor_name_match,
        "vendor_erp": vendor_match.vendor_name if vendor_match else "",
        "vendor_invoice": invoice.vendor_name,
        "discrepancies": discrepancies,
        "warnings": warnings,
        "erp_total": erp_total,
    }

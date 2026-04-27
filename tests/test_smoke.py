from pathlib import Path

from invoice_auditor.agents.business_validation import run as run_business_validation
from invoice_auditor.tools.data_completeness_checker import check_completeness
from invoice_auditor.tools.data_harvester import harvest_data
from invoice_auditor.tools.insight_reporter import generate_report
from invoice_auditor.tools.invoice_watcher import watch_invoices


def test_watch_invoices_discovers_fallback_and_orphan_files() -> None:
    invoices = watch_invoices("data/invoices")
    filenames = {invoice["filename"] for invoice in invoices}

    assert "INV_DE_004.pdf" in filenames
    assert "Actual_invoice.pdf" in filenames


def test_harvest_data_parses_invoice_pdf_without_llm() -> None:
    data = harvest_data("data/invoices/INV_EN_001.pdf")

    assert data["invoice_number"] == "INV-1001"
    assert data["po_number"] == "PO-1001"
    assert len(data["line_items"]) == 3
    assert data["total_amount"] == 1617.0


def test_business_validation_detects_sample_discrepancy() -> None:
    data = harvest_data("data/invoices/INV_EN_001.pdf")
    completeness = check_completeness(data)
    validation = run_business_validation(data, completeness_result=completeness)

    assert validation["is_valid"] is False
    assert any(discrepancy["field"].startswith("unit_price") for discrepancy in validation["line_discrepancies"])


def test_generate_report_writes_expected_assets() -> None:
    data = harvest_data("data/invoices/INV_EN_002.pdf")
    completeness = check_completeness(data)
    validation = run_business_validation(data, completeness_result=completeness)

    report = generate_report(
        data,
        validation,
        invoice_file="INV_EN_002.pdf",
        completeness_result=completeness,
        translation_notes="offline test",
    )

    asset_paths = [Path(path) for path in report["assets"].values()]
    try:
        for asset_path in asset_paths:
            assert asset_path.exists()
    finally:
        for asset_path in asset_paths:
            if asset_path.exists():
                asset_path.unlink()

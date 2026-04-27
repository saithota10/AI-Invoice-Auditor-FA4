from typing import Any

from pydantic import BaseModel, Field


class LineItem(BaseModel):
    item_code: str = ""
    description: str = ""
    qty: float = 0
    unit_price: float = 0
    amount: float = 0
    currency: str = ""


class InvoiceData(BaseModel):
    invoice_number: str = ""
    invoice_date: str = ""
    vendor_name: str = ""
    vendor_id: str = ""
    po_number: str = ""
    billing_address: str = ""
    currency: str = ""
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: float = 0
    tax_amount: float = 0
    total_amount: float = 0
    due_date: str = ""
    original_language: str = ""
    raw_text: str = ""


class EmailMeta(BaseModel):
    sender: str
    subject: str
    received_timestamp: str
    language: str
    attachments: list[str]


class ERPLineItem(BaseModel):
    item_code: str
    description: str
    qty: float
    unit_price: float
    currency: str


class PurchaseOrder(BaseModel):
    po_number: str
    vendor_id: str
    line_items: list[ERPLineItem]


class Vendor(BaseModel):
    vendor_id: str
    vendor_name: str
    country: str
    currency: str


class SKU(BaseModel):
    item_code: str
    category: str
    uom: str
    gst_rate: float


class LineDiscrepancy(BaseModel):
    field: str
    invoice_value: str
    erp_value: str
    severity: str = "medium"


class ValidationResult(BaseModel):
    po_number: str = ""
    is_valid: bool = True
    missing_fields: list[str] = Field(default_factory=list)
    line_discrepancies: list[LineDiscrepancy] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    translation_confidence: float = 1.0
    recommendation: str = ""


class RAGResponse(BaseModel):
    query: str
    answer: str
    source_chunks: list[str] = Field(default_factory=list)
    relevance_score: float = 0.0
    groundedness_score: float = 0.0
    context_relevance_score: float = 0.0


class AuditReport(BaseModel):
    invoice_file: str
    invoice_data: InvoiceData
    validation_result: ValidationResult
    status: str = "pending"
    completeness_result: dict[str, Any] = Field(default_factory=dict)
    translation_notes: str = ""
    generated_at: str = ""
    report_assets: dict[str, str] = Field(default_factory=dict)
    review_history: list[dict[str, str]] = Field(default_factory=list)
    human_decision: str = ""

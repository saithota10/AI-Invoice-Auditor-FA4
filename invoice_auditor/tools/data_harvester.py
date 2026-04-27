import json
import re
from datetime import datetime
from pathlib import Path

import pytesseract
from PIL import Image

from invoice_auditor.llm import llm_complete_json, llm_enabled, llm_vision
from invoice_auditor.prompts import EXTRACTION_IMAGE_PROMPT, EXTRACTION_PROMPT

SPANISH_MONTHS = {
    "enero": "January",
    "febrero": "February",
    "marzo": "March",
    "abril": "April",
    "mayo": "May",
    "junio": "June",
    "julio": "July",
    "agosto": "August",
    "septiembre": "September",
    "setiembre": "September",
    "octubre": "October",
    "noviembre": "November",
    "diciembre": "December",
}

DATE_PATTERNS = [
    r"(?:Invoice Date|Date|Fecha|Rechnungsdatum)\s*:\s*([^\n]+)",
]

INVOICE_NUMBER_PATTERNS = [
    r"(?:Invoice\s*(?:No|Number)?|Invoice|Iuvotce|Factura\s*No|Rechnungsnummer)\s*:\s*([A-Z]{2,5}[-A-Z0-9]+)",
]

PO_PATTERNS = [
    r"(?:PO Reference|PO No|PO|Referencia de pedido|Bestellnummer)\s*:\s*([A-Z]{2,5}-\d+)",
]

TOTAL_PATTERNS = {
    "subtotal": [r"(?mi)^\s*(?:Subtotal|Zwischensumme)\b.*?:?\s*([$€]?\s*[\d.,]+(?:\s*[$€])?)\s*$"],
    "tax_amount": [r"(?mi)^\s*(?:Tax.*?|IVA.*?|MwSt.*?)\b.*?:?\s*([$€]?\s*[\d.,]+(?:\s*[$€])?)\s*$"],
    "total_amount": [r"(?mi)^\s*(?:Total Amount Due|Total|Gesamtbetrag)\b.*?:?\s*([$€]?\s*[\d.,]+(?:\s*[$€])?)\s*$"],
}

HEADER_KEYWORDS = (
    "invoice",
    "iuvotce",
    "factura",
    "rechnungsnummer",
    "date:",
    "fecha:",
    "rechnungsdatum",
    "po ",
    "po:",
    "referencia de pedido",
    "bestellnummer",
)


def _extract_pdf(file_path: str) -> str:
    import fitz

    doc = fitz.open(file_path)
    text = ""
    for page in doc:
        text += page.get_text()
    doc.close()
    return text


def _extract_docx(file_path: str) -> str:
    from docx import Document

    doc = Document(file_path)
    return "\n".join(p.text for p in doc.paragraphs)


def _extract_image_text_with_tesseract(file_path: str) -> str:
    with Image.open(file_path) as image:
        return pytesseract.image_to_string(image)


def _extract_image_text_with_llm(file_path: str) -> str:
    return llm_vision(
        image_path=file_path,
        prompt=EXTRACTION_IMAGE_PROMPT,
        trace_name="data_harvester_ocr",
    )


def _clean_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.replace("\u00a0", " ")).strip()


def _parse_amount(value: str) -> float:
    cleaned = value.strip()
    cleaned = cleaned.replace("$", "").replace("€", "")
    cleaned = re.sub(r"[A-Z]{3}$", "", cleaned).strip()
    cleaned = cleaned.replace(",", "")
    try:
        return float(cleaned)
    except ValueError:
        return 0.0


def _normalize_invoice_number(value: str) -> str:
    normalized = value.strip().upper()
    normalized = re.sub(r"INV-[IL](\d{3})", r"INV-1\1", normalized)
    return normalized


def _parse_date_value(value: str) -> str:
    raw = value.strip().replace(".", ".")
    for fmt in ("%d %B %Y", "%d %b %Y", "%d-%b-%Y", "%d %B, %Y", "%d.%m.%Y"):
        try:
            return datetime.strptime(raw, fmt).date().isoformat()
        except ValueError:
            continue

    translated = raw.lower()
    for month, english in SPANISH_MONTHS.items():
        translated = translated.replace(month, english)
    translated = translated.replace(" de ", " ")

    for fmt in ("%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(translated.title(), fmt).date().isoformat()
        except ValueError:
            continue

    return ""


def _find_first(patterns: list[str], text: str) -> str:
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)
        if match:
            return _clean_line(match.group(1))
    return ""


def _infer_language(raw_text: str) -> str:
    lower = raw_text.lower()
    if "factura" in lower or "referencia de pedido" in lower:
        return "es"
    if "rechnungsnummer" in lower or "bestellnummer" in lower:
        return "de"
    return "en"


def _extract_header(lines: list[str]) -> tuple[str, str]:
    if not lines:
        return "", ""

    vendor_name = lines[0]
    address_lines: list[str] = []
    for line in lines[1:]:
        lower = line.lower()
        if any(keyword in lower for keyword in HEADER_KEYWORDS):
            break
        address_lines.append(line)

    return vendor_name, ", ".join(address_lines)


def _extract_currency(raw_text: str) -> str:
    if "€" in raw_text:
        return "EUR"
    if "$" in raw_text:
        return "USD"

    upper = raw_text.upper()
    for currency in ("USD", "EUR", "INR", "VND"):
        if currency in upper:
            return currency

    return ""


def _extract_pipe_items(lines: list[str], currency: str) -> list[dict]:
    items: list[dict] = []
    for line in lines:
        if "SKU-" not in line:
            continue
        if "|" not in line:
            continue

        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 5:
            continue

        items.append(
            {
                "item_code": parts[0],
                "description": parts[1],
                "qty": _parse_amount(parts[2]),
                "unit_price": _parse_amount(parts[3]),
                "amount": _parse_amount(parts[4]),
                "currency": currency,
            }
        )

    return items


def _extract_single_item(lines: list[str], currency: str) -> list[dict]:
    description = _find_first([r"Description\s*:\s*([^\n]+)"], "\n".join(lines))
    quantity = _find_first([r"Quantity\s*:\s*([^\n]+)"], "\n".join(lines))
    unit_price = _find_first([r"Unit Price\s*:\s*([^\n]+)"], "\n".join(lines))

    if not description:
        return []

    qty_match = re.search(r"[\d.]+", quantity)
    qty = _parse_amount(qty_match.group(0)) if qty_match else 0.0

    return [
        {
            "item_code": "",
            "description": description,
            "qty": qty,
            "unit_price": _parse_amount(unit_price),
            "amount": round(qty * _parse_amount(unit_price), 2),
            "currency": currency,
        }
    ]


def _extract_ocr_items(lines: list[str], currency: str) -> list[dict]:
    items: list[dict] = []
    for line in lines:
        cleaned = line.replace("$", "").replace("€", "")
        match = re.match(
            r"^([A-Za-z][A-Za-z\s]+?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)\s+(\d+(?:\.\d+)?)$",
            cleaned,
        )
        if not match:
            continue

        description, qty, unit_price, amount = match.groups()
        if description.lower().startswith(("item", "subtotal", "total", "tax")):
            continue

        items.append(
            {
                "item_code": "",
                "description": description.strip(),
                "qty": _parse_amount(qty),
                "unit_price": _parse_amount(unit_price),
                "amount": _parse_amount(amount),
                "currency": currency,
            }
        )

    return items


def _extract_line_items(lines: list[str], currency: str) -> list[dict]:
    items = _extract_pipe_items(lines, currency)
    if items:
        return items

    items = _extract_single_item(lines, currency)
    if items:
        return items

    return _extract_ocr_items(lines, currency)


def _extract_total(label: str, raw_text: str) -> float:
    for pattern in TOTAL_PATTERNS[label]:
        match = re.search(pattern, raw_text, flags=re.IGNORECASE)
        if match:
            return _parse_amount(match.group(1))
    return 0.0


def _looks_parsed(data: dict) -> bool:
    return any(
        (
            data.get("vendor_name"),
            data.get("invoice_number"),
            data.get("po_number"),
            data.get("line_items"),
            data.get("total_amount"),
        )
    )


def _parse_invoice_text(raw_text: str) -> dict:
    lines = [_clean_line(line) for line in raw_text.splitlines() if _clean_line(line)]
    vendor_name, billing_address = _extract_header(lines)
    currency = _extract_currency(raw_text)

    invoice_number = _normalize_invoice_number(_find_first(INVOICE_NUMBER_PATTERNS, raw_text))
    invoice_date = _parse_date_value(_find_first(DATE_PATTERNS, raw_text))
    po_number = _find_first(PO_PATTERNS, raw_text).upper()
    line_items = _extract_line_items(lines, currency)

    if not currency:
        for item in line_items:
            if item.get("currency"):
                currency = item["currency"]
                break

    subtotal = _extract_total("subtotal", raw_text)
    tax_amount = _extract_total("tax_amount", raw_text)
    total_amount = _extract_total("total_amount", raw_text)

    return {
        "invoice_number": invoice_number,
        "invoice_date": invoice_date,
        "vendor_name": vendor_name,
        "vendor_id": "",
        "po_number": po_number,
        "billing_address": billing_address,
        "currency": currency,
        "line_items": line_items,
        "subtotal": subtotal,
        "tax_amount": tax_amount,
        "total_amount": total_amount,
        "due_date": "",
        "original_language": _infer_language(raw_text),
    }


def _fallback_llm_parse(raw_text: str, trace_name: str) -> dict:
    prompt = EXTRACTION_PROMPT.format(text=raw_text)
    data = llm_complete_json(prompt, trace_name=trace_name)
    data.setdefault("original_language", _infer_language(raw_text))
    return data


def harvest_data(file_path: str) -> dict:
    """Extracts structured invoice data from PDF, DOCX, or image files."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        raw_text = _extract_pdf(file_path)
    elif suffix in (".docx", ".doc"):
        raw_text = _extract_docx(file_path)
    elif suffix in (".png", ".jpg", ".jpeg", ".tiff", ".bmp"):
        raw_text = _extract_image_text_with_tesseract(file_path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

    if not raw_text.strip() and suffix in (".png", ".jpg", ".jpeg", ".tiff", ".bmp") and llm_enabled():
        raw_text = _extract_image_text_with_llm(file_path)

    if not raw_text.strip():
        return {"error": "No text extracted", "raw_text": "", "source_format": suffix}

    data = _parse_invoice_text(raw_text)

    if not _looks_parsed(data) and llm_enabled():
        try:
            data = _fallback_llm_parse(raw_text, trace_name="data_harvester_extract")
        except Exception:
            pass

    if suffix in (".png", ".jpg", ".jpeg", ".tiff", ".bmp") and not _looks_parsed(data) and llm_enabled():
        try:
            raw_response = _extract_image_text_with_llm(file_path)
            parsed_response = json.loads(raw_response)
            parsed_response["raw_text"] = raw_text
            parsed_response["source_format"] = "image"
            parsed_response.setdefault("original_language", _infer_language(raw_text))
            return parsed_response
        except (json.JSONDecodeError, ValueError):
            pass

    data["raw_text"] = raw_text
    data["source_format"] = "image" if suffix in (".png", ".jpg", ".jpeg", ".tiff", ".bmp") else suffix
    return data

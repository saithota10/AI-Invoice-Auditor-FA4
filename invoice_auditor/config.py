import json
import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
INVOICES_DIR = DATA_DIR / "incoming"
ERP_DIR = DATA_DIR / "ERP_mockdata"
VECTOR_STORE_DIR = BASE_DIR / "vector_store"
REPORTS_DIR = BASE_DIR / "reports"
VALIDATION_RULES_FILE = DATA_DIR / "validation_rules.json"
ENV_FILE = BASE_DIR / ".env"

load_dotenv(ENV_FILE)

INVOICES_DIR.mkdir(exist_ok=True)
VECTOR_STORE_DIR.mkdir(exist_ok=True)
REPORTS_DIR.mkdir(exist_ok=True)

LLM_MODELS = {
    "reasoning_model": "bedrock/amazon.nova-lite-v1:0",
    "rag_model": "bedrock/cohere.command-r-plus-v1:0",
    "translation_model": "helsinki-nlp",
}

EMBEDDING_MODELS = {
    "amazon_titan": "cohere.embed-english-v3",
}

REASONING_MODEL = os.getenv("REASONING_MODEL", LLM_MODELS["reasoning_model"])
RAG_MODEL = os.getenv("RAG_MODEL", LLM_MODELS["rag_model"])
TRANSLATION_MODEL = os.getenv("TRANSLATION_MODEL", LLM_MODELS["translation_model"])

# Backward-compatible aliases used throughout the existing codebase.
LLM_MODEL = os.getenv("LLM_MODEL", REASONING_MODEL)
VISION_MODEL = os.getenv("VISION_MODEL", REASONING_MODEL)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", EMBEDDING_MODELS["amazon_titan"])

DEFAULT_VALIDATION_RULES: dict[str, bool] = {
    "invoice_number": True,
    "invoice_date": True,
    "vendor_name": True,
    "po_number": True,
    "line_items": True,
    "total_amount": True,
    "currency": True,
    "tax_amount": False,
    "due_date": False,
    "billing_address": False,
}


def load_validation_rules() -> dict[str, bool]:
    if not VALIDATION_RULES_FILE.exists():
        return DEFAULT_VALIDATION_RULES.copy()

    try:
        raw_rules = json.loads(VALIDATION_RULES_FILE.read_text())
    except (OSError, json.JSONDecodeError):
        return DEFAULT_VALIDATION_RULES.copy()

    if not isinstance(raw_rules, dict):
        return DEFAULT_VALIDATION_RULES.copy()

    merged = DEFAULT_VALIDATION_RULES.copy()
    merged.update({str(key): bool(value) for key, value in raw_rules.items()})
    return merged


def save_validation_rules(rules: dict[str, bool]) -> None:
    cleaned_rules = {str(key): bool(value) for key, value in rules.items()}
    VALIDATION_RULES_FILE.write_text(json.dumps(cleaned_rules, indent=2))


VALIDATION_RULES = load_validation_rules()

LANGFUSE_SECRET_KEY = os.getenv("LANGFUSE_SECRET_KEY", "")
LANGFUSE_PUBLIC_KEY = os.getenv("LANGFUSE_PUBLIC_KEY", "")
LANGFUSE_HOST = os.getenv("LANGFUSE_HOST", "https://cloud.langfuse.com")

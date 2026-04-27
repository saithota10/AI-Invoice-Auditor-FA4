from __future__ import annotations

from langdetect import detect
from transformers import MarianMTModel, MarianTokenizer

from invoice_auditor.config import TRANSLATION_MODEL

MODEL_CACHE: dict[str, tuple[MarianTokenizer, MarianMTModel]] = {}

SUPPORTED_MODELS = {
    "de": "Helsinki-NLP/opus-mt-de-en",
    "es": "Helsinki-NLP/opus-mt-es-en",
}

LANGUAGE_ALIASES = {
    "de": "de",
    "deutsch": "de",
    "german": "de",
    "es": "es",
    "espanol": "es",
    "español": "es",
    "spanish": "es",
    "en": "en",
    "english": "en",
}


def _normalize_language(source_language: str = "") -> str:
    normalized = source_language.strip().lower()
    return LANGUAGE_ALIASES.get(normalized, normalized)


def get_model(src_lang: str) -> tuple[MarianTokenizer, MarianMTModel]:
    model_name = SUPPORTED_MODELS[src_lang]

    if model_name not in MODEL_CACHE:
        tokenizer = MarianTokenizer.from_pretrained(model_name)
        model = MarianMTModel.from_pretrained(model_name)
        MODEL_CACHE[model_name] = (tokenizer, model)

    return MODEL_CACHE[model_name]


def translate_text(text: str, source_language: str = "") -> dict:
    """Translate text to English using local MarianMT models when available."""
    if not text.strip():
        return {
            "translated_text": text,
            "source_language": _normalize_language(source_language) or "unknown",
            "confidence": 1.0,
            "notes": "Empty text",
        }

    normalized_source = _normalize_language(source_language)
    detected_lang = normalized_source

    if not detected_lang:
        try:
            detected_lang = _normalize_language(detect(text))
        except Exception:
            detected_lang = "unknown"

    if detected_lang in ("en", "unknown"):
        return {
            "translated_text": text,
            "source_language": detected_lang,
            "confidence": 1.0 if detected_lang == "en" else 0.5,
            "notes": "Already English" if detected_lang == "en" else "Language detection unavailable",
        }

    if detected_lang not in SUPPORTED_MODELS:
        return {
            "translated_text": text,
            "source_language": detected_lang,
            "confidence": 0.4,
            "notes": f"No local {TRANSLATION_MODEL} translation model configured for '{detected_lang}'",
        }

    try:
        tokenizer, model = get_model(detected_lang)
        inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        translated_tokens = model.generate(**inputs, max_length=512)
        translated_text = tokenizer.decode(translated_tokens[0], skip_special_tokens=True)
        return {
            "translated_text": translated_text,
            "source_language": detected_lang,
            "confidence": 0.9,
            "notes": f"Translated using {TRANSLATION_MODEL} ({SUPPORTED_MODELS[detected_lang]})",
        }
    except Exception as exc:
        return {
            "translated_text": text,
            "source_language": detected_lang,
            "confidence": 0.3,
            "notes": f"Translation failed: {exc}",
        }

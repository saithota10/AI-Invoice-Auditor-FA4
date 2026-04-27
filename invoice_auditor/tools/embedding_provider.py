import json
import os

import numpy as np
from sentence_transformers import SentenceTransformer

from invoice_auditor.config import EMBEDDING_MODEL

_model: SentenceTransformer | None = None

BEDROCK_EMBEDDING_MODELS = {
    "cohere.embed-english-v3",
    "cohere.embed-multilingual-v3",
    "cohere.embed-v4:0",
}


def _normalize_model_name(model_name: str) -> str:
    return model_name.removeprefix("bedrock/")


def is_bedrock_embedding_model(model_name: str = EMBEDDING_MODEL) -> bool:
    return _normalize_model_name(model_name) in BEDROCK_EMBEDDING_MODELS


def _get_sentence_transformer() -> SentenceTransformer:
    global _model
    if _model is None:
        _model = SentenceTransformer(EMBEDDING_MODEL)
    return _model


def _extract_embeddings(payload: dict) -> list[list[float]]:
    embeddings = payload.get("embeddings", {})
    if isinstance(embeddings, dict):
        if "float" in embeddings:
            return embeddings["float"]
        if "int8" in embeddings:
            return embeddings["int8"]
    if isinstance(embeddings, list):
        return embeddings
    raise ValueError("Unexpected Bedrock embedding response payload")


def _bedrock_client():
    import boto3

    region = os.getenv("AWS_DEFAULT_REGION", "us-east-1")
    return boto3.client("bedrock-runtime", region_name=region)


def _embed_with_bedrock(texts: list[str], input_type: str) -> np.ndarray:
    body = json.dumps(
        {
            "texts": texts,
            "input_type": input_type,
            "embedding_types": ["float"],
        }
    )
    model_id = _normalize_model_name(EMBEDDING_MODEL)

    response = _bedrock_client().invoke_model(
        body=body,
        modelId=model_id,
        accept="application/json",
        contentType="application/json",
    )
    payload = json.loads(response["body"].read())
    return np.array(_extract_embeddings(payload), dtype="float32")


def _embed_with_sentence_transformers(texts: list[str]) -> np.ndarray:
    model = _get_sentence_transformer()
    embeddings = model.encode(texts, show_progress_bar=False)
    return np.array(embeddings, dtype="float32")


def embed_texts(texts: list[str], input_type: str = "search_document") -> np.ndarray:
    if not texts:
        return np.empty((0, 0), dtype="float32")

    if is_bedrock_embedding_model():
        try:
            return _embed_with_bedrock(texts, input_type=input_type)
        except Exception:
            # Fall back to local embeddings so indexing/search stays usable if Bedrock is unavailable.
            return _embed_with_sentence_transformers(texts)

    return _embed_with_sentence_transformers(texts)

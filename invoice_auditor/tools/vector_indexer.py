import pickle

import faiss
import numpy as np

from invoice_auditor.config import VECTOR_STORE_DIR
from invoice_auditor.tools.embedding_provider import embed_texts


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 100) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        if chunk.strip():
            chunks.append(chunk.strip())
        start += chunk_size - overlap
    return chunks


def index_document(text: str, doc_id: str, metadata: dict | None = None) -> dict:
    """Converts document text into embeddings and stores in FAISS vector store."""
    chunks = _chunk_text(text)

    if not chunks:
        return {"indexed": False, "error": "No text to index", "doc_id": doc_id}

    embeddings_np = np.array(embed_texts(chunks, input_type="search_document")).astype("float32")

    index_path = VECTOR_STORE_DIR / "faiss.index"
    meta_path = VECTOR_STORE_DIR / "metadata.pkl"

    if index_path.exists():
        index = faiss.read_index(str(index_path))
        with open(meta_path, "rb") as f:
            all_meta = pickle.load(f)
        if index.d != embeddings_np.shape[1]:
            index = faiss.IndexFlatIP(embeddings_np.shape[1])
            all_meta = []
    else:
        dim = embeddings_np.shape[1]
        index = faiss.IndexFlatIP(dim)
        all_meta = []

    faiss.normalize_L2(embeddings_np)
    index.add(embeddings_np)  # pyrefly: ignore[missing-argument]

    for i, chunk in enumerate(chunks):
        all_meta.append(
            {
                "doc_id": doc_id,
                "chunk_index": i,
                "text": chunk,
                **(metadata or {}),
            }
        )

    faiss.write_index(index, str(index_path))
    with open(meta_path, "wb") as f:
        pickle.dump(all_meta, f)

    return {
        "indexed": True,
        "doc_id": doc_id,
        "num_chunks": len(chunks),
        "total_vectors": index.ntotal,
    }

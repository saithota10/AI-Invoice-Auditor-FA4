import pickle

import faiss
import numpy as np

from invoice_auditor.config import VECTOR_STORE_DIR
from invoice_auditor.tools.embedding_provider import embed_texts


def semantic_search(query: str, top_k: int = 10) -> list[dict]:
    """Performs semantic similarity search on indexed invoice documents."""
    index_path = VECTOR_STORE_DIR / "faiss.index"
    meta_path = VECTOR_STORE_DIR / "metadata.pkl"

    if not index_path.exists():
        return []

    index = faiss.read_index(str(index_path))

    with open(meta_path, "rb") as f:
        all_meta = pickle.load(f)

    query_np = np.array(embed_texts([query], input_type="search_query")).astype("float32")
    if query_np.size == 0 or index.d != query_np.shape[1]:
        return []
    faiss.normalize_L2(query_np)

    scores, indices = index.search(query_np, min(top_k, index.ntotal))

    results: list[dict] = []
    for score, idx in zip(scores[0], indices[0]):
        if idx < 0:
            continue
        meta = all_meta[idx]
        results.append(
            {
                "text": meta["text"],
                "doc_id": meta["doc_id"],
                "chunk_index": meta["chunk_index"],
                "score": float(score),
            }
        )

    return results

from __future__ import annotations

import os
from typing import Tuple, Optional

import faiss
import numpy as np

from config import (
    EMBEDDING_DIM,
    FAISS_INDEX_PATH,
    FAISS_IDS_PATH,
    FAISS_DISTANCE_THRESHOLD,
    FAISS_K,
    EMBEDDINGS_DIR,
)


def _load_person_embeddings(person_id: int) -> Optional[np.ndarray]:
    path = os.path.join(EMBEDDINGS_DIR, f"person_{person_id}.npy")
    if not os.path.exists(path):
        return None
    arr = np.load(path)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return arr.astype("float32")


def build_faiss_index(all_person_ids) -> None:
    """
    Rebuild FAISS index from all persons' embeddings.

    all_person_ids: iterable of person IDs that have embeddings files.
    """
    embeddings_list = []
    id_list = []

    for pid in all_person_ids:
        emb = _load_person_embeddings(pid)
        if emb is None or emb.size == 0:
            continue
        embeddings_list.append(emb)
        id_list.extend([pid] * emb.shape[0])

    if not embeddings_list:
        # No embeddings yet: remove old index if any.
        if os.path.exists(FAISS_INDEX_PATH):
            os.remove(FAISS_INDEX_PATH)
        if os.path.exists(FAISS_IDS_PATH):
            os.remove(FAISS_IDS_PATH)
        return

    X = np.vstack(embeddings_list).astype("float32")
    ids = np.array(id_list, dtype="int64")

    index = faiss.IndexFlatL2(EMBEDDING_DIM)
    index.add(X)

    os.makedirs(os.path.dirname(FAISS_INDEX_PATH), exist_ok=True)
    faiss.write_index(index, FAISS_INDEX_PATH)
    np.save(FAISS_IDS_PATH, ids)


def _load_index_and_ids():
    if not (os.path.exists(FAISS_INDEX_PATH) and os.path.exists(FAISS_IDS_PATH)):
        return None, None
    index = faiss.read_index(FAISS_INDEX_PATH)
    ids = np.load(FAISS_IDS_PATH)
    return index, ids


def search_embedding(
    embedding: np.ndarray,
) -> Tuple[Optional[int], Optional[float]]:
    """
    Search the closest person for a single embedding.

    Returns (person_id, distance) or (None, None) if no suitable match.
    """
    index, ids = _load_index_and_ids()
    if index is None or ids is None or index.ntotal == 0:
        return None, None

    x = embedding.astype("float32").reshape(1, -1)
    distances, indices = index.search(x, FAISS_K)
    d0 = float(distances[0][0])
    idx0 = int(indices[0][0])
    person_id = int(ids[idx0])

    if d0 > FAISS_DISTANCE_THRESHOLD:
        return None, d0
    return person_id, d0


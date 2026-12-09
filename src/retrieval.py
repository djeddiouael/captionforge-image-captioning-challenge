"""Embedding index and kNN retrieval for caption candidates.

The retrieval branch is what injects the *dataset style* into the pipeline:
for a test image we fetch the captions of its nearest training images (in a
vision embedding space such as RemoteCLIP) and use them both as
  * candidate captions, and
  * pseudo-references for the MBR reranker.
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import numpy as np


def l2_normalize(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def knn_search(
    queries: np.ndarray,
    gallery: np.ndarray,
    gallery_keys: Sequence[str],
    k: int = 10,
    exclude: Iterable[str] | None = None,
) -> list[list[tuple[str, float]]]:
    """Cosine kNN. Inputs are L2-normalised internally.

    Returns, for every query, a list of ``(key, cosine_similarity)`` sorted by
    decreasing similarity. ``exclude`` removes keys (e.g. the query itself when
    searching inside the same set).
    """
    q = l2_normalize(queries)
    g = l2_normalize(gallery)
    if q.shape[1] != g.shape[1]:
        raise ValueError(f"dim mismatch: queries {q.shape}, gallery {g.shape}")
    if len(gallery_keys) != len(g):
        raise ValueError("gallery_keys length must match gallery rows")

    exclude_set = set(exclude or [])
    sims = q @ g.T  # (n_queries, n_gallery)

    results: list[list[tuple[str, float]]] = []
    for row in sims:
        order = np.argsort(-row)
        hits: list[tuple[str, float]] = []
        for idx in order:
            key = gallery_keys[idx]
            if key in exclude_set:
                continue
            hits.append((key, float(row[idx])))
            if len(hits) >= k:
                break
        results.append(hits)
    return results


def neighbor_captions(
    neighbors: Sequence[Sequence[tuple[str, float]]],
    captions: dict[str, Sequence[str]],
    per_neighbor: int = 2,
) -> list[list[str]]:
    """Expand retrieved neighbours into a list of candidate captions.

    ``per_neighbor`` limits how many of each neighbour's 5 references are used,
    which keeps the pool diverse without exploding in size.
    """
    pools: list[list[str]] = []
    for hits in neighbors:
        pool: list[str] = []
        for key, _score in hits:
            refs = list(captions.get(key, []))
            pool.extend(refs[:per_neighbor])
        pools.append(pool)
    return pools


def save_embeddings(path: str | Path, keys: Sequence[str], vectors: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, keys=np.array(list(keys)), vectors=np.asarray(vectors, dtype=np.float32))


def load_embeddings(path: str | Path) -> tuple[list[str], np.ndarray]:
    data = np.load(Path(path), allow_pickle=False)
    keys = [str(k) for k in data["keys"].tolist()]
    return keys, data["vectors"].astype(np.float32)

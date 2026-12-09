"""Sanity checks for src/retrieval.py.  Run: python scripts/check_retrieval.py"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.retrieval import (  # noqa: E402
    knn_search,
    l2_normalize,
    load_embeddings,
    neighbor_captions,
    save_embeddings,
)


def main() -> None:
    rng = np.random.default_rng(0)
    gallery = l2_normalize(rng.normal(size=(20, 8)))
    keys = [f"img_{i:02d}" for i in range(20)]

    # Query = gallery[3] + small noise -> img_03 must be the first hit.
    query = gallery[3] + 0.01 * rng.normal(size=8)
    hits = knn_search(query[None, :], gallery, keys, k=3)[0]
    print("top-3:", [(k, round(s, 3)) for k, s in hits])
    assert hits[0][0] == "img_03"

    # exclude works
    hits_ex = knn_search(query[None, :], gallery, keys, k=3, exclude={"img_03"})[0]
    assert hits_ex[0][0] != "img_03"

    # batch of queries keeps the row order
    batch = knn_search(np.stack([gallery[0], gallery[5]]), gallery, keys, k=1)
    assert [h[0][0] for h in batch] == ["img_00", "img_05"]

    # neighbour expansion uses up to `per_neighbor` refs per hit
    caps = {k: [f"{k}_r{i}" for i in range(5)] for k in keys}
    pools = neighbor_captions([hits], caps, per_neighbor=2)
    print("pool size:", len(pools[0]), "first:", pools[0][:2])
    assert len(pools[0]) == 3 * 2

    # save / load round-trip
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "emb.npz"
        save_embeddings(p, keys, gallery)
        keys2, vecs2 = load_embeddings(p)
        assert keys2 == keys and np.allclose(vecs2, gallery)

    print("\nALL RETRIEVAL CHECKS PASSED")


if __name__ == "__main__":
    main()

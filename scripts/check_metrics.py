"""Sanity checks for src/metrics.py and src/data.py.

Run:  python scripts/check_metrics.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data import CaptionDataset, train_val_split  # noqa: E402
from src.metrics import (  # noqa: E402
    cider_d,
    evaluate,
    ptb_tokenize,
)

# A tiny 4-image corpus. CIDEr-D needs >1 image: with N images, an n-gram's
# weight is tf * (log N - log df), so N == 1 (or df == N) makes every weight 0.
CORPUS = {
    "a.jpg": ["an airport with intersecting runways surrounded by farmland ."],
    "b.jpg": ["a residential area with many green trees and houses ."],
    "c.jpg": ["a river winding through a dense forest ."],
    "d.jpg": ["several white cars parked in a parking lot ."],
}


def approx(a: float, b: float, tol: float = 1e-3) -> bool:
    return abs(a - b) <= tol


def check_identity() -> None:
    """hyp == ref on every image must max every metric."""
    hyp = {k: refs[0] for k, refs in CORPUS.items()}
    scores = evaluate(hyp, CORPUS)
    print("identity:", {k: round(v, 6) for k, v in scores.items()})
    assert approx(scores["CIDEr-D_x10"], 10.0), scores
    assert approx(scores["BLEU-4"], 100.0), scores
    assert approx(scores["ROUGE-L"], 100.0), scores
    assert approx(scores["CIDEr-D"], 1.0), scores


def check_disjoint() -> None:
    hyp = {k: "zzz qqq xyz" for k in CORPUS}
    scores = evaluate(hyp, CORPUS)
    print("disjoint:", {k: round(v, 6) for k, v in scores.items()})
    assert scores["CIDEr-D_x10"] == 0.0, scores
    assert scores["BLEU-4"] < 1e-6, scores
    assert scores["ROUGE-L"] == 0.0, scores


def check_partial_and_bounds() -> None:
    hyp = {k: refs[0] for k, refs in CORPUS.items()}
    hyp["a.jpg"] = "an airport with runways next to farmland ."
    scores = evaluate(hyp, CORPUS)
    print("partial:", {k: round(v, 4) for k, v in scores.items()})
    assert 0.0 < scores["CIDEr-D_x10"] < 10.0
    assert scores["BLEU-4"] < 100.0 and scores["ROUGE-L"] < 100.0


def check_single_image_cider_is_zero() -> None:
    """Documented pycocoevalcap edge case: CIDEr-D is undefined/degenerate for N=1."""
    cap = "an airport with intersecting runways surrounded by farmland ."
    mean, _ = cider_d([ptb_tokenize(cap)], [[ptb_tokenize(cap)]])
    print("single-image CIDEr-D (documented degenerate case):", mean)
    assert mean == 0.0


def check_tokenizer_idempotent() -> None:
    raw = "There is an airport built in abandoned land next to the field ."
    once = ptb_tokenize(raw)
    twice = ptb_tokenize(" ".join(once))
    print("tokenizer:", once[:8], "...")
    assert once == twice, (once, twice)
    assert "." in once and "field" in once


def check_datasets() -> None:
    train = CaptionDataset(ROOT / "train_nwpu", kind="train")
    test = CaptionDataset(ROOT / "test_nwpu_images", kind="test")
    print(f"train images={len(train)} test images={len(test)}")
    assert len(train) == 4500, len(train)
    assert len(test) == 100, len(test)

    k = train.keys()[0]
    assert len(train.captions(k)) == 5
    img = train.image(k)
    assert img.size == (224, 224) and img.mode == "RGB", (img.size, img.mode)

    tkeys = test.keys()
    assert tkeys[0] == "001.jpg" and tkeys[-1] == "100.jpg", (tkeys[0], tkeys[-1])

    tr, va = train_val_split(train.keys(), val_frac=0.1, seed=42)
    print(f"split: train={len(tr)} val={len(va)} (disjoint={not set(tr) & set(va)})")
    assert len(tr) == 4050 and len(va) == 450
    assert not set(tr) & set(va)


def main() -> None:
    check_identity()
    check_disjoint()
    check_partial_and_bounds()
    check_single_image_cider_is_zero()
    check_tokenizer_idempotent()
    check_datasets()
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()

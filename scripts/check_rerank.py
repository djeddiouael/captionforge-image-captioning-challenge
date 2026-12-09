"""Sanity checks for src/rerank.py.  Run: python scripts/check_rerank.py"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.rerank import (  # noqa: E402
    candidate_statistics,
    fuse_candidates,
    mbr_rerank,
    mbr_scores,
    select_mbr,
)

REFS = [
    "an airport with intersecting runways surrounded by farmland .",
    "a triangular airstrip surrounded by green farmland .",
    "there is almost no vegetation near the airport .",
]

GOOD = "an airport with intersecting runways surrounded by farmland ."
OK = "an airport with runways next to farmland ."
BAD = "a cat sleeping on a blue sofa in a living room ."


def check_dedupe_and_fuse() -> None:
    pool = fuse_candidates([GOOD, BAD], ["  " + GOOD, OK, ""])
    print("fused pool:", len(pool), "->", [p[:28] for p in pool])
    assert len(pool) == 3, pool


def check_mbr_prefers_good() -> None:
    scores = mbr_scores([GOOD, OK, BAD], REFS)
    print("mbr scores:", {k[:20]: round(v, 3) for k, v in scores.items()})
    assert scores[GOOD] > scores[OK] > scores[BAD]


def check_select_and_rerank() -> None:
    best, _ = select_mbr([BAD, OK, GOOD], REFS)
    print("select_mbr ->", best[:45])
    assert best == GOOD

    out = mbr_rerank(
        {"001.jpg": [BAD, OK, GOOD], "002.jpg": [BAD, REFS[1]]},
        {"001.jpg": REFS, "002.jpg": REFS},
    )
    print("rerank:", {k: v[:35] for k, v in out.items()})
    assert out["001.jpg"] == GOOD
    assert out["002.jpg"] == REFS[1]

    stats = candidate_statistics({"001.jpg": [BAD, OK, GOOD], "002.jpg": [BAD]})
    print("pool stats:", {k: round(v, 2) for k, v in stats.items()})


def check_length_penalty() -> None:
    # A very short candidate should lose once the length penalty is applied.
    short = "airport ."
    best_no_pen, _ = select_mbr([short, OK], REFS)
    best_pen, _ = select_mbr([short, OK], REFS, length_penalty=0.5)
    print("length penalty:", "no-pen ->", best_no_pen[:25], "| pen ->", best_pen[:25])
    assert best_pen == OK


def main() -> None:
    check_dedupe_and_fuse()
    check_mbr_prefers_good()
    check_select_and_rerank()
    check_length_penalty()
    print("\nALL RERANK CHECKS PASSED")


if __name__ == "__main__":
    main()

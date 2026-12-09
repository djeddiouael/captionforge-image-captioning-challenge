"""Minimum Bayes Risk (MBR) reranking for caption candidates.

Why this matters for Track 3
----------------------------
The primary metric is CIDEr-D, computed against hidden references. Instead of
trusting a single decoder output, we build a *pool* of candidate captions per
image (generated captions, retrieved neighbour captions, template variants) and
pick the candidate that maximises its **expected CIDEr-D against a set of
pseudo-references** (retrieved neighbours + other candidates). This is the
"combine multiple approaches + rerank" idea requested by the jury, and it
optimises the ranking metric directly.

The pseudo-references act as a stand-in for the hidden references. The better
they reflect the dataset style, the better MBR works -- which is why retrieval
on RemoteCLIP/CLIP embeddings matters.
"""

from __future__ import annotations

from collections import Counter
from typing import Iterable, Sequence

from .metrics import bleu4, cider_d, ptb_tokenize, rouge_l


def _dedupe(items: Iterable[str]) -> list[str]:
    """Case/space-insensitive dedupe while preserving order."""
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if not item or not item.strip():
            continue
        norm = " ".join(item.lower().split())
        if norm in seen:
            continue
        seen.add(norm)
        out.append(item.strip())
    return out


def fuse_candidates(*candidate_lists: Sequence[str]) -> list[str]:
    """Merge several candidate lists into one deduplicated pool."""
    merged: list[str] = []
    for lst in candidate_lists:
        merged.extend(lst)
    return _dedupe(merged)


def _pair_scores(
    candidate: str,
    pseudo_refs: Sequence[str],
    metric: str,
) -> float:
    """Average similarity of ``candidate`` against the pseudo-reference corpus.

    CIDEr-D's IDF is corpus level, so a single (candidate, reference) pair is
    degenerate. We therefore treat every pseudo-reference caption as one
    document and score the candidate against each of them, then average --
    which is exactly the MBR expectation we want.
    """
    tok = ptb_tokenize(candidate)
    ref_toks = [ptb_tokenize(r) for r in pseudo_refs]
    n = len(ref_toks)
    hyp = [tok] * n
    refs = [[r] for r in ref_toks]
    if metric == "cider":
        mean, _ = cider_d(hyp, refs)
        return mean
    if metric == "bleu":
        return bleu4(hyp, refs)
    if metric == "rouge":
        return rouge_l(hyp, refs)
    raise ValueError(f"unknown metric: {metric!r}")


def mbr_scores(
    candidates: Sequence[str],
    pseudo_refs: Sequence[str],
    metric: str = "cider",
) -> dict[str, float]:
    """Expected score of every candidate against the pseudo-references."""
    refs = _dedupe(pseudo_refs)
    if len(refs) < 2:
        raise ValueError("MBR needs >=2 pseudo-references (CIDEr-D is degenerate otherwise)")

    scores: dict[str, float] = {}
    for cand in candidates:
        scores[cand] = _pair_scores(cand, refs, metric)
    return scores


def select_mbr(
    candidates: Sequence[str],
    pseudo_refs: Sequence[str],
    metric: str = "cider",
    length_penalty: float = 0.0,
) -> tuple[str, dict[str, float]]:
    """Return ``(best_caption, scores)`` according to MBR.

    ``length_penalty`` adds a small bonus for candidates whose token count is
    close to the median pseudo-reference length, which stabilises BLEU-4 and
    ROUGE-L (very short captions are penalised).
    """
    pool = _dedupe(candidates)
    if not pool:
        raise ValueError("empty candidate pool")

    scores = mbr_scores(pool, pseudo_refs, metric=metric)

    if length_penalty:
        lengths = sorted(len(ptb_tokenize(r)) for r in pseudo_refs)
        target = lengths[len(lengths) // 2]
        for cand in list(scores):
            n = len(ptb_tokenize(cand))
            scores[cand] -= length_penalty * abs(n - target) / max(1, target)

    best = max(scores, key=scores.get)
    return best, scores


def mbr_rerank(
    candidate_pools: dict[str, Sequence[str]],
    pseudo_refs: dict[str, Sequence[str]],
    metric: str = "cider",
    length_penalty: float = 0.0,
    keep_top: int | None = None,
) -> dict[str, str]:
    """Rerank a pool for every image key.

    Parameters
    ----------
    candidate_pools : key -> list of candidate captions
    pseudo_refs     : key -> list of pseudo-reference captions (>=2)
    keep_top        : if set, truncate each output pool to this many candidates
                      (useful to keep only plausible captions before scoring)
    """
    if set(candidate_pools) != set(pseudo_refs):
        raise ValueError("candidate_pools and pseudo_refs must share the same keys")

    result: dict[str, str] = {}
    for key, pool in candidate_pools.items():
        refs = _dedupe(pseudo_refs[key])
        cands = _dedupe(pool)
        if keep_top is not None:
            cands = cands[:keep_top]
        best, _ = select_mbr(cands, refs, metric=metric, length_penalty=length_penalty)
        result[key] = best
    return result


def candidate_statistics(pools: dict[str, Sequence[str]]) -> dict[str, float]:
    """Small helper for reports/ablations."""
    sizes = [len(_dedupe(p)) for p in pools.values()]
    return {
        "images": float(len(sizes)),
        "mean_pool_size": sum(sizes) / max(1, len(sizes)),
        "min_pool_size": float(min(sizes) if sizes else 0),
        "max_pool_size": float(max(sizes) if sizes else 0),
    }


def select_mbr_plus_clip(
    candidates: Sequence[str],
    references: Sequence[str],
    image_vec,
    text_vecs,
    metric: str = "cider",
    clip_weight: float = 0.3,
    length_penalty: float = 0.0,
    keep_top: int | None = None,
):
    """Blend MBR score with CLIPScore(image, candidate).

    ``image_vec``: (D,) L2-normalized.
    ``text_vecs``: (N, D) L2-normalized, same order as filtered candidates.
    Returns (best_caption, score).
    """
    import numpy as np

    items = _dedupe(candidates)
    refs = _dedupe(references)
    if not items:
        return "", 0.0
    if not refs:
        return items[0], 0.0
    if keep_top is not None and keep_top > 0:
        items = items[:keep_top]

    ref_lens = [len(ptb_tokenize(r)) for r in refs]
    target_len = sorted(ref_lens)[len(ref_lens) // 2]
    ref_tokens = [ptb_tokenize(r) for r in refs]

    mbr_scores = []
    for cand in items:
        cand_tokens = ptb_tokenize(cand)
        if metric == "cider":
            score, _ = cider_d([cand_tokens], [ref_tokens])
            score /= 10.0
        elif metric == "bleu":
            score = bleu4([cand_tokens], [ref_tokens])
        elif metric == "rouge":
            score = rouge_l([cand_tokens], [ref_tokens])
        else:
            raise ValueError(f"unsupported metric: {metric!r}")
        if length_penalty:
            delta = abs(len(cand_tokens) - target_len) / max(1.0, target_len)
            score -= length_penalty * delta
        mbr_scores.append(score)

    # CLIP cosine similarity in [-1,1] -> [0,1]
    clip_scores = (text_vecs[: len(items)] @ image_vec.reshape(-1)).astype(float)
    clip_scores = (clip_scores + 1.0) / 2.0

    # normalize MBR to [0,1] within candidate set for stable blending
    m = np.array(mbr_scores, dtype=float)
    if len(m) > 1 and (m.max() - m.min()) > 1e-8:
        m_norm = (m - m.min()) / (m.max() - m.min())
    else:
        m_norm = np.ones_like(m)

    blended = (1.0 - clip_weight) * m_norm + clip_weight * clip_scores
    idx = int(np.argmax(blended))
    return items[idx], float(blended[idx])

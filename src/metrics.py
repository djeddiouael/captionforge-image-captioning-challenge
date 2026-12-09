"""Evaluation metrics for NWPU-Captions (Track 3).

These are faithful Python-3 ports of the reference implementations in
``pycocoevalcap`` (coco-caption), so local ablations stay comparable with the
challenge server:

  * CIDEr-D : primary metric, reported on a 0-1 scale by the platform.
              (pycocoevalcap returns the 0-10 scale, so ``evaluate`` divides
              by 10 and also exposes the raw value.)
  * BLEU-4  : percentage (0-100).
  * ROUGE-L : percentage (0-100).

Scoring protocol notes
----------------------
* References in ``train_captions.json`` are already PTB-tokenised: tokens are
  space separated and punctuation is detached (e.g. ``"farmland ."``).
  ``ptb_tokenize`` reproduces that style for raw model output so both sides are
  tokenised identically.
* CIDEr-D document frequency is computed per *image* (union of its references),
  exactly like pycocoevalcap.
* ROUGE-L uses max(precision) and max(recall) taken independently over the
  references, then F_beta with beta=1.2 -- this differs from the "per-reference
  F then max" shortcut used in the starter notebook.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from typing import Iterable, Sequence

# Punctuation detached by PTB-style tokenisation.
_PUNCT = re.compile(r"([.,!?;:()\[\]{}\"'`/])")


def ptb_tokenize(text: str, lowercase: bool = True) -> list[str]:
    """Tokenise a caption in PTB style.

    The NWPU references already look PTB-tokenised, so this function is
    idempotent on them (running it twice yields the same tokens).
    """
    if not isinstance(text, str):
        raise TypeError(f"expected str, got {type(text).__name__}")
    if lowercase:
        text = text.lower()
    text = _PUNCT.sub(r" \1 ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text.split()


# --------------------------------------------------------------------------- #
# n-gram helpers
# --------------------------------------------------------------------------- #
def _ngram_counts(tokens: Sequence[str], n: int) -> dict[tuple[str, ...], int]:
    counts: dict[tuple[str, ...], int] = defaultdict(int)
    for k in range(1, n + 1):
        for i in range(len(tokens) - k + 1):
            counts[tuple(tokens[i : i + k])] += 1
    return counts


# --------------------------------------------------------------------------- #
# BLEU-4 (corpus level, port of pycocoevalcap BleuScorer)
# --------------------------------------------------------------------------- #
def bleu4(
    hypotheses: Sequence[Sequence[str]],
    references: Sequence[Sequence[Sequence[str]]],
    reflen_option: str | None = None,
    max_n: int = 4,
) -> float:
    """Corpus BLEU-4 on a 0-1 scale.

    ``reflen_option`` follows coco-caption: ``"average"`` if the corpus has a
    single sentence, ``"closest"`` otherwise. Pass ``"shortest"`` to change it.
    """
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")
    if reflen_option is None:
        reflen_option = "average" if len(hypotheses) == 1 else "closest"

    tiny, small = 1e-15, 1e-9
    guess = [0] * max_n
    correct = [0] * max_n
    testlen_total = 0
    reflen_total = 0.0

    for hyp, refs in zip(hypotheses, references):
        testlen = len(hyp)
        counts = _ngram_counts(hyp, max_n)

        maxcounts: dict[tuple[str, ...], int] = {}
        reflens: list[int] = []
        for ref in refs:
            reflens.append(len(ref))
            for ngram, c in _ngram_counts(ref, max_n).items():
                maxcounts[ngram] = max(maxcounts.get(ngram, 0), c)

        if reflen_option == "closest":
            reflen = min((abs(l - testlen), l) for l in reflens)[1]
        elif reflen_option == "shortest":
            reflen = min(reflens)
        elif reflen_option == "average":
            reflen = float(sum(reflens)) / len(reflens)
        else:
            raise ValueError(f"unsupported reflen_option: {reflen_option!r}")

        testlen_total += testlen
        reflen_total += reflen
        for k in range(max_n):
            guess[k] += max(0, testlen - k)  # k is 0-based -> (k+1)-grams
        for ngram, c in counts.items():
            correct[len(ngram) - 1] += min(maxcounts.get(ngram, 0), c)

    bleu = 1.0
    for k in range(max_n):
        bleu *= (correct[k] + tiny) / (guess[k] + small)
    ratio = (testlen_total + tiny) / (reflen_total + small)
    brevity = 1.0 if ratio >= 1.0 else math.exp(1.0 - 1.0 / ratio)
    return bleu ** (1.0 / max_n) * brevity


# --------------------------------------------------------------------------- #
# ROUGE-L (port of pycocoevalcap Rouge)
# --------------------------------------------------------------------------- #
def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for token_a in a:
        cur = [0] * (len(b) + 1)
        for j, token_b in enumerate(b, start=1):
            if token_a == token_b:
                cur[j] = prev[j - 1] + 1
            else:
                cur[j] = max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1]


def rouge_l(
    hypotheses: Sequence[Sequence[str]],
    references: Sequence[Sequence[Sequence[str]]],
    beta: float = 1.2,
) -> float:
    """Mean ROUGE-L F-measure on a 0-1 scale."""
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")

    scores: list[float] = []
    for hyp, refs in zip(hypotheses, references):
        if not hyp:
            scores.append(0.0)
            continue
        prec: list[float] = []
        rec: list[float] = []
        for ref in refs:
            if not ref:
                continue
            lcs = _lcs_length(ref, hyp)
            prec.append(lcs / float(len(hyp)))
            rec.append(lcs / float(len(ref)))
        if not prec:
            scores.append(0.0)
            continue
        prec_max = max(prec)
        rec_max = max(rec)
        if prec_max != 0 and rec_max != 0:
            score = ((1 + beta**2) * prec_max * rec_max) / (
                rec_max + beta**2 * prec_max
            )
        else:
            score = 0.0
        scores.append(score)
    return float(sum(scores) / len(scores)) if scores else 0.0


# --------------------------------------------------------------------------- #
# CIDEr-D (port of pycocoevalcap CiderScorer)
# --------------------------------------------------------------------------- #
def cider_d(
    hypotheses: Sequence[Sequence[str]],
    references: Sequence[Sequence[Sequence[str]]],
    n: int = 4,
    sigma: float = 6.0,
) -> tuple[float, list[float]]:
    """CIDEr-D on the pycocoevalcap 0-10 scale.

    Returns ``(mean, per_image)``. Divide the mean by 10 to get the 0-1 scale
    used by the challenge platform (see :func:`evaluate`).
    """
    if len(hypotheses) != len(references):
        raise ValueError("hypotheses and references must have the same length")

    cooked_refs = [[_ngram_counts(ref, n) for ref in refs] for refs in references]
    cooked_hyps = [_ngram_counts(hyp, n) for hyp in hypotheses]

    # Document frequency: an n-gram counts once per image (union of its refs).
    document_frequency: dict[tuple[str, ...], float] = defaultdict(float)
    for refs in cooked_refs:
        seen = {ngram for ref in refs for ngram in ref}
        for ngram in seen:
            document_frequency[ngram] += 1

    ref_len = math.log(float(len(cooked_refs))) if cooked_refs else 0.0

    def counts2vec(counts):
        vec = [defaultdict(float) for _ in range(n)]
        norm = [0.0] * n
        length = 0
        for ngram, term_freq in counts.items():
            df = math.log(max(1.0, document_frequency[ngram]))
            k = len(ngram) - 1
            vec[k][ngram] = float(term_freq) * (ref_len - df)
            norm[k] += vec[k][ngram] ** 2
            if k == 1:
                length += term_freq
        norm = [math.sqrt(x) for x in norm]
        return vec, norm, length

    def sim(vec_hyp, vec_ref, norm_hyp, norm_ref, length_hyp, length_ref):
        delta = float(length_hyp - length_ref)
        val = [0.0] * n
        for k in range(n):
            for ngram in vec_hyp[k]:
                val[k] += min(vec_hyp[k][ngram], vec_ref[k].get(ngram, 0.0)) * vec_ref[k].get(
                    ngram, 0.0
                )
            if norm_hyp[k] != 0 and norm_ref[k] != 0:
                val[k] /= norm_hyp[k] * norm_ref[k]
            val[k] *= math.exp(-(delta**2) / (2 * sigma**2))
        return val

    per_image: list[float] = []
    for test, refs in zip(cooked_hyps, cooked_refs):
        vec, norm, length = counts2vec(test)
        score = [0.0] * n
        for ref in refs:
            vec_ref, norm_ref, length_ref = counts2vec(ref)
            part = sim(vec, vec_ref, norm, norm_ref, length, length_ref)
            for k in range(n):
                score[k] += part[k]
        score_avg = (sum(score) / n) / len(refs) * 10.0
        per_image.append(score_avg)

    mean = float(sum(per_image) / len(per_image)) if per_image else 0.0
    return mean, per_image


# --------------------------------------------------------------------------- #
# High-level evaluation
# --------------------------------------------------------------------------- #
def evaluate(
    hypotheses: dict[str, str],
    references: dict[str, Iterable[str]],
    lowercase: bool = True,
) -> dict[str, float]:
    """Compute CIDEr-D (0-1), BLEU-4 (%), ROUGE-L (%) like the server.

    ``hypotheses`` maps filename -> caption string.
    ``references`` maps filename -> iterable of reference caption strings.
    Both dicts must share exactly the same keys.
    """
    if set(hypotheses) != set(references):
        missing = set(references) - set(hypotheses)
        extra = set(hypotheses) - set(references)
        raise ValueError(f"key mismatch: missing={sorted(missing)[:5]} extra={sorted(extra)[:5]}")

    keys = sorted(hypotheses)
    hyp_tokens = [ptb_tokenize(hypotheses[k], lowercase=lowercase) for k in keys]
    ref_tokens = [
        [ptb_tokenize(r, lowercase=lowercase) for r in references[k]] for k in keys
    ]

    cider_raw, _ = cider_d(hyp_tokens, ref_tokens)
    return {
        "CIDEr-D": cider_raw / 10.0,   # 0-1 scale, platform convention
        "CIDEr-D_x10": cider_raw,      # 0-10 scale, pycocoevalcap convention
        "BLEU-4": bleu4(hyp_tokens, ref_tokens) * 100.0,
        "ROUGE-L": rouge_l(hyp_tokens, ref_tokens) * 100.0,
    }

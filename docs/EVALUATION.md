# Evaluation protocol

The local metrics in `src/metrics.py` are faithful ports of `pycocoevalcap` (the COCO caption evaluation toolkit), so that local ablations remain comparable with the challenge server.

## Why fidelity matters

The challenge ranks teams by **CIDEr-D**, with BLEU-4 and ROUGE-L as secondary metrics. A locally re-implemented metric that differs from the server (different tokeniser, different averaging, different scale) would make every ablation decision unreliable.

## Metric definitions

### CIDEr-D

- n-grams of order 1–4, `sigma = 6.0`.
- Counts are clipped against the references.
- Each n-gram is weighted by `tf * (log N - log df)`, where `df` is the number of **images** whose reference set contains it. IDF is therefore computed once over the **whole evaluated corpus**.
- A Gaussian length penalty `exp(-(Δlen)² / 2σ²)` is applied per n-gram order.
- Per image: mean over n-gram orders, then mean over references.
- pycocoevalcap multiplies by 10; the challenge platform reports the **0–1 scale**, i.e. `score / 10`.

**Critical caveat:** `N = 1` (a single image) makes `log N - log df = 0` for every n-gram, so CIDEr-D is always 0. Evaluation must use a multi-image corpus (here: a 450-image validation split).

### BLEU-4

- Corpus-level clipped n-gram precision for orders 1–4.
- Effective reference length: `closest` when several images are scored, `average` for a single sentence (coco-caption convention).
- Standard brevity penalty.
- Reported in **percent** (×100).

### ROUGE-L

- Longest common subsequence between hypothesis and reference tokens.
- `precision = LCS / |hyp|`, `recall = LCS / |ref|`.
- `max(precision)` and `max(recall)` are taken **independently** over the references, then combined as `F_β` with `β = 1.2`.
- Reported in **percent** (×100).

> This differs from the “per-reference F-score then max” shortcut used in the starter notebook, which inflates the score.

## Tokenisation

NWPU references are already PTB-tokenised: punctuation is detached and tokens are space-separated, e.g.

```
"There is an airport built in abandoned land next to the field ."
```

`ptb_tokenize()` reproduces that style for raw model output (lowercase, punctuation detached, whitespace collapsed). It is **idempotent** on the references, so hypotheses and references are always tokenised consistently.

## Scale conventions

| Key returned by `evaluate()` | Meaning |
|---|---|
| `CIDEr-D` | 0–1, platform convention |
| `CIDEr-D_x10` | 0–10, pycocoevalcap convention |
| `BLEU-4` | percent |
| `ROUGE-L` | percent |

Reference values to beat (official CPU baseline, public leaderboard):

| Metric | Baseline |
|---|---|
| CIDEr-D | 0.161 |
| BLEU-4 | 3.14 % |
| ROUGE-L | 23.58 % |

## Validation split

- `train_val_split(keys, val_frac=0.1, seed=42)` → **4,050 train / 450 validation** images.
- The split is at the image level: all five references of an image stay together.
- The validation split is used for every ablation; the 100 test images have no public references, so they cannot be scored locally.

## Reproducing the checks

```bash
python scripts/check_metrics.py
```

The script asserts, among others:

- identity → CIDEr-D = 1.0 (0–1), BLEU-4 = 100, ROUGE-L = 100;
- disjoint captions → all scores ≈ 0;
- partial overlap → strictly between 0 and the maximum;
- tokeniser idempotence on dataset-style references;
- the documented `N = 1` CIDEr-D degeneracy;
- dataset sizes (4,500 / 100) and split sizes (4,050 / 450).

## Known differences vs the server

- The server's tokeniser is not public; we mimic PTB and lowercase both sides for consistency. Absolute scores may differ slightly, but relative comparisons (ablations) are unaffected.
- The hidden test references are unavailable, so local scores are computed on the validation split from the training data. Expect test scores to differ by a few points.

# Architecture

This document describes how CaptionForge is put together and why.

## 1. Problem setting

- **Task**: generate one English caption per remote-sensing image (aerial / satellite).
- **Data**: NWPU-Captions — 4,500 training images, 5 references each (22,500 captions), 100 test images.
- **Metrics**: **CIDEr-D (primary)**, BLEU-4, ROUGE-L.

Two properties of the data shape the design:

1. **Strong domain gap.** Generic captioners (BLIP trained on COCO) describe ground-level scenes and use the wrong vocabulary for aerial imagery.
2. **Highly stereotyped references.** The reference corpus reuses a small set of scene words and sentence patterns (`green`, `trees`, `residential`, `parking lot`, `runway`, `farmland`, …). CIDEr-D rewards overlap with exactly those n-grams.

## 2. System overview

```
image ──► RemoteCLIP encoder ──► embeddings ──► kNN over train gallery
                                                   │
                                                   ├─► candidate captions
                                                   └─► pseudo-references
image ──► BLIP (zero-shot / LoRA) ──► candidates ──┐
                                                   ▼
                                      MBR reranking (expected CIDEr-D)
                                                   ▼
                                          submission.json
```

Each stage is independently replaceable and ablatable.

## 3. Components

### 3.1 Data layer — `src/data.py`

`CaptionDataset` abstracts away the storage format:

- extracted folder (`train_nwpu/images/` + `train_nwpu/train_captions.json`) **or**
- original `.zip` archive.

It exposes `keys()`, `image(key)` (RGB), `captions(key)` and `all_captions()`.
`train_val_split()` splits at the **image** level so no caption leaks between train and validation.

### 3.2 Metrics layer — `src/metrics.py`

Faithful Python-3 ports of `pycocoevalcap` (CIDEr-D, BLEU-4, ROUGE-L). Details and caveats are in [`EVALUATION.md`](EVALUATION.md).

### 3.3 Retrieval layer — `src/retrieval.py`, `src/embed.py`

- `RemoteClipEncoder` loads **RemoteCLIP ViT-B-32** (`chendelong/RemoteCLIP`) through `open_clip`; `HFClipEncoder` is a generic fallback.
- `encode_dataset()` produces L2-normalised image embeddings.
- `knn_search()` returns the top-k most similar training images (cosine).
- `neighbor_captions()` expands the hits into candidate captions, taking the first `per_neighbor` references of each hit.

Retrieval serves two roles: it supplies **candidate captions** (style transfer from the dataset) and **pseudo-references** for MBR.

### 3.4 Generation layer — BLIP

`scripts/eval_baseline.py` runs zero-shot BLIP with greedy or beam decoding. The same interface can host a LoRA-fine-tuned captioner later without touching the reranker. `scripts/run_gpu_pipeline.py` adds beam **and** sampled candidates so the reranker has a diverse pool.

### 3.5 Reranking layer — `src/rerank.py`

Given a candidate pool `C` and pseudo-references `R` for an image, MBR selects

```
c* = argmax_{c ∈ C}  (1/|R|) Σ_{r ∈ R}  sim(c, r)
```

where `sim` is CIDEr-D. Because CIDEr-D's IDF is corpus-level, each pseudo-reference is treated as one document (a single (candidate, reference) pair is degenerate — see `EVALUATION.md`).

Options:

- `fuse_candidates()` — deduplicate case/space-insensitively, preserve order.
- `keep_top` — truncate implausible candidates before scoring.
- `length_penalty` — penalise deviation from the median reference length, stabilising BLEU-4 / ROUGE-L.

### 3.6 Submission layer

The challenge expects a JSON object mapping every filename `001.jpg … 100.jpg` to a non-empty caption. `scripts/run_gpu_pipeline.py` writes this layout and validates:

- exactly 100 keys,
- keys are the zero-padded names,
- all values are non-empty strings.

The same script can run in `--mode val` to produce the ablation scores on the 450 held-out training images.

## 4. Design decisions

| Decision | Rationale |
|---|---|
| RemoteCLIP instead of generic CLIP | Aerial/satellite domain; better neighbour quality |
| ViT-B-32 instead of ViT-L-14 | CPU feasibility (ViT-L is several times slower) |
| Retrieval + generation fusion | Style from the corpus + flexibility of a generative model |
| MBR with CIDEr-D | Directly targets the primary ranking metric |
| Validation split of 450 images | CIDEr-D needs a corpus; 10 images is statistically meaningless |
| Precompute/cache embeddings | Makes ablation runs cheap on CPU |

## 5. Failure modes to study

- Retriever returns visually similar but semantically different scenes → pseudo-references mislead MBR.
- Candidate pool lacks the correct scene word → MBR cannot recover it.
- Very short captions → BLEU-4 / ROUGE-L collapse (mitigated by `length_penalty` and `min_length`).
- Test-time domain shift (different sensors / resolutions) → retrieval degrades.

## 6. Extension points

- Replace BLIP with a LoRA-tuned Qwen2-VL / LLaVA captioner.
- Add CLIPScore to the MBR objective.
- Classify the scene first (zero-shot or fine-tuned) and restrict retrieval to that class.
- Ensemble several captioners before reranking.

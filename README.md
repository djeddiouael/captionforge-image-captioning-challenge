# CaptionForge

**Advanced Remote Sensing Image Captioning using RemoteCLIP, BLIP, Visual Retrieval and MBR Reranking.**

CaptionForge is a modular research pipeline built for the *Remote Sensing Generative AI Challenge* — **Track 3: Remote Sensing Image Captioning (NWPU-Captions)**. Rather than trusting a single generic captioner, it combines **visual retrieval** with **generative captioning** and reranks the resulting candidate pool using **Minimum Bayes Risk (MBR) decoding driven by CIDEr-D**.

---

## Why this design

Generic captioners such as BLIP are trained on everyday photographs (COCO) and describe aerial scenes with the wrong vocabulary ("a large building"), while the NWPU-Captions reference corpus is highly stereotyped (*green trees, residential area, parking lot, runways, farmland, …*). The primary ranking metric is also **CIDEr-D**, which rewards n-gram overlap with that corpus.

Two consequences drive the architecture:

1. **Domain gap** → a remote-sensing-aware visual encoder (RemoteCLIP) is used to retrieve visually similar training images and reuse their captions as candidates.
2. **Metric alignment** → a pool of candidates (generated + retrieved) is reranked by their *expected CIDEr-D* against pseudo-references, i.e. **MBR decoding**, which optimises the ranking metric directly.

Every component is independent and ablatable, which makes the experimental analysis required by the challenge straightforward.

---

## Pipeline

```
                        ┌───────────────────────────────┐
                        │  RemoteCLIP (ViT-B-32)        │
 Image ────────────────►│  image embeddings             │
                        └───────────────┬───────────────┘
                                        │ kNN retrieval
                                        ▼
                        ┌───────────────────────────────┐
                        │  Neighbour captions           │
                        │  • candidates                 │
                        │  • pseudo-references          │
                        └───────────────┬───────────────┘
                                        │
 Image ────► BLIP / LoRA ──► candidates ─┤
                                        ▼
                        ┌───────────────────────────────┐
                        │  MBR reranking (CIDEr-D)      │
                        └───────────────┬───────────────┘
                                        ▼
                                 submission.json
```

---

## Components

| Module | Purpose | Status |
|---|---|---|
| `src/metrics.py` | CIDEr-D, BLEU-4, ROUGE-L — faithful ports of `pycocoevalcap` | Implemented · unit-tested |
| `src/data.py` | `CaptionDataset` (zip **or** extracted folder) + image-level train/val split | Implemented · unit-tested |
| `src/retrieval.py` | Cosine kNN, neighbour-caption expansion, embedding cache I/O | Implemented · unit-tested |
| `src/embed.py` | RemoteCLIP ViT-B-32 via `open_clip` + Hugging Face CLIP fallback | Implemented |
| `src/rerank.py` | Candidate fusion + MBR reranking (CIDEr-D / BLEU / ROUGE) | Implemented · unit-tested |
| `scripts/eval_baseline.py` | Zero-shot BLIP captioning + local evaluation | Implemented |
| `scripts/run_gpu_pipeline.py` | End-to-end T4 pipeline: index → candidates → retrieval → MBR → submission | Implemented |
| `scripts/check_*.py` | Sanity/regression checks for every module | Implemented |
| `notebooks/baseline_track3_nwpu_captioning.ipynb` | Official starter baseline (attribution below) | Provided |
| `notebooks/CaptionForge_Colab_T4_Pipeline.ipynb` | Ready-to-run Colab T4 notebook | Provided |

> The end-to-end submission pipeline is implemented in `scripts/run_gpu_pipeline.py`
> and packaged as a Colab notebook — see [`docs/COLAB_T4.md`](docs/COLAB_T4.md).

---

## Repository layout

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml
├── docs/
│   ├── ARCHITECTURE.md
│   ├── COLAB_T4.md
│   ├── DATASET.md
│   ├── EVALUATION.md
│   ├── PUBLICATION.md
│   └── STATUS.md
├── notebooks/
│   ├── CaptionForge_Colab_T4_Pipeline.ipynb
│   └── baseline_track3_nwpu_captioning.ipynb
├── scripts/
│   ├── check_metrics.py
│   ├── check_rerank.py
│   ├── check_retrieval.py
│   ├── eval_baseline.py
│   └── run_gpu_pipeline.py
└── src/
    ├── __init__.py
    ├── data.py
    ├── embed.py
    ├── metrics.py
    ├── rerank.py
    └── retrieval.py
```

---

## Installation

Tested with **Python 3.12** on **CPU-only** (no GPU required for the components).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate
pip install -r requirements.txt
```

`open_clip_torch` is only needed for the RemoteCLIP encoder; the metrics, data and MBR modules have no heavy dependencies beyond NumPy.

### GPU / Colab (T4)

The full pipeline is ready for a free **Colab T4** GPU:

- notebook: [`notebooks/CaptionForge_Colab_T4_Pipeline.ipynb`](notebooks/CaptionForge_Colab_T4_Pipeline.ipynb)
- guide: [`docs/COLAB_T4.md`](docs/COLAB_T4.md)
- script: `scripts/run_gpu_pipeline.py`

```bash
# end-to-end submission (100 test images)
python scripts/run_gpu_pipeline.py --stage all --mode test --data-dir data --device cuda

# validation ablation on 450 held-out images
python scripts/run_gpu_pipeline.py --stage all --mode val --data-dir data --device cuda --limit 450
```

The script caches embeddings and captions under `outputs/cache/`, so an
interrupted Colab session resumes where it stopped.

---

## Data (not redistributed)

The NWPU-Captions data used in the challenge is **not included** in this repository (see [`docs/PUBLICATION.md`](docs/PUBLICATION.md) and [`docs/DATASET.md`](docs/DATASET.md)). To run the code, place the official files as follows:

```
train_nwpu/
├── images/                 # NWPU_*.jpg  (4,500 training images, 224×224)
└── train_captions.json     # { "NWPU_xxxx.jpg": [5 captions], ... }

test_nwpu_images/           # 001.jpg … 100.jpg  (100 test images, 224×224)
```

`src/data.py` also accepts the original `.zip` archives directly.

---

## Quick validation

These run on CPU in seconds and validate the whole evaluation layer:

```bash
python scripts/check_metrics.py
python scripts/check_rerank.py
python scripts/check_retrieval.py
```

Expected: three `ALL ... CHECKS PASSED` lines.

---

## Baseline

The official CPU baseline is **zero-shot BLIP-base** (`Salesforce/blip-image-captioning-base`). Reference leaderboard scores:

| Metric | Official baseline |
|---|---|
| **CIDEr-D** (primary) | **0.161** |
| BLEU-4 | 3.14 % |
| ROUGE-L | 23.58 % |

Run the local calibration baseline (downloads ~1 GB of weights the first time):

```bash
# 12-image smoke test on the validation split
python scripts/eval_baseline.py --split val --limit 12 --out outputs/smoke.json

# full 450-image validation split (honest local reference)
python scripts/eval_baseline.py --split val --out outputs/baseline_val.json

# generate a submission for the 100 test images
python scripts/eval_baseline.py --split test --out submission.json
```

---

## Evaluation protocol

The local metrics deliberately mirror `pycocoevalcap`, because the challenge server reports CIDEr-D on a 0–1 scale and BLEU-4 / ROUGE-L as percentages. Key details (full discussion in [`docs/EVALUATION.md`](docs/EVALUATION.md)):

- **CIDEr-D needs a corpus.** With a single image every IDF weight collapses to zero, so evaluation is always done on a multi-image split (450-image validation set).
- **ROUGE-L** takes `max(precision)` and `max(recall)` *independently* over the references (β = 1.2), not the max of per-reference F-scores.
- **Tokenisation** follows the PTB style already used by the NWPU references (`"farmland ."`), and is idempotent on them.
- `evaluate()` returns `CIDEr-D` (0–1), `CIDEr-D_x10` (0–10) and BLEU-4 / ROUGE-L in percent.

---

## Roadmap

- [x] Faithful, tested evaluation layer (CIDEr-D / BLEU-4 / ROUGE-L)
- [x] Robust dataset loader (zip or folder) + image-level validation split
- [x] Retrieval utilities and RemoteCLIP / CLIP encoders
- [x] MBR reranking with candidate fusion
- [x] Zero-shot BLIP baseline script
- [x] End-to-end T4 pipeline (`scripts/run_gpu_pipeline.py`): RemoteCLIP index, BLIP candidates, retrieval, MBR, submission
- [x] Ready-to-run Colab T4 notebook + guide
- [ ] Execute the pipeline on T4 and record the validation ablation (baseline → +retrieval → +MBR)
- [ ] Optional LoRA fine-tuning of BLIP
- [ ] Technical report (2 pages) with failure cases

---

## Design notes

- **Candidate diversity matters.** MBR only helps if the pool contains good and varied candidates; fusion de-duplicates case/space-insensitively while preserving order.
- **Pseudo-references are the weak link.** Retrieved neighbour captions approximate the hidden references; better retrieval (RemoteCLIP over generic CLIP) directly improves MBR.
- **Length control.** `select_mbr(..., length_penalty=...)` can bias toward the median reference length, stabilising BLEU-4 and ROUGE-L.
- **CPU-friendly.** Embeddings and generated candidates are cached as `.npz`/JSON so that reranking and ablation runs are cheap.

---

## Attribution

- **NWPU-Captions** dataset and the challenge starter notebook are provided by the course / challenge organisers and are **not redistributed** here.
- **RemoteCLIP** — *RemoteCLIP: A Vision Language Foundation Model for Remote Sensing* (Liu et al.).
- **BLIP** — *Bootstrapping Language-Image Pre-training* (Li et al.), `Salesforce/blip-image-captioning-base`.
- **pycocoevalcap** — reference implementations of CIDEr-D, BLEU and ROUGE-L (COCO caption evaluation).

---

## License and data policy

No open-source license is granted by this repository unless one is added later by the authors; all rights remain with them. The competition datasets and course materials are **not** included and must be obtained through the official distribution channels. See [`docs/PUBLICATION.md`](docs/PUBLICATION.md) for the exact list of excluded files and reasons.

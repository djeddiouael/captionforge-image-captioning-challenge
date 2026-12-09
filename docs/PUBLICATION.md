# Publication record — what is and is not in this repository

This repository is a **public** code release of the CaptionForge project. It contains source code, scripts, documentation and configuration only. Third-party data and course material are deliberately excluded.

## Included

- `src/` — all Python modules (`metrics`, `data`, `retrieval`, `embed`, `rerank`)
- `scripts/` — validation checks, baseline, and the end-to-end `run_gpu_pipeline.py`
- `notebooks/baseline_track3_nwpu_captioning.ipynb` — starter baseline (attribution: challenge organisers)
- `notebooks/CaptionForge_Colab_T4_Pipeline.ipynb` — ready-to-run Colab T4 pipeline
- `notebooks/CaptionForge_GPU_Environment_Setup.ipynb` — Colab environment setup (user-provided)
- `config/default.yaml`
- `requirements.txt`
- `README.md`, `.gitignore`
- `docs/` — architecture, evaluation, dataset, status, Colab guide and this record

## Excluded

| Path | Type | Files | Size | Reason |
|---|---|---|---|---|
| `train_nwpu/images/` | `NWPU_*.jpg` | 4,500 | ≈ 104.7 MB | Competition dataset — redistribution not authorised |
| `train_nwpu/train_captions.json` | JSON | 1 | 1,682.5 KB (≈ 1.64 MB) | Derived from the competition dataset — redistribution not authorised |
| `test_nwpu_images/` | `001.jpg … 100.jpg` | 100 | 2.31 MB | Competition test set — redistribution not authorised |
| `Mini-Project 2 Remote Sensing Generative AI Challenge (1).pdf` | PDF | 1 | 73.2 KB | Course/challenge material — no explicit redistribution permission |
| `src/__pycache__/` | `*.pyc` | 6 | ≈ 42.4 KB | Python bytecode build artifacts, not source |
| `baseline_track3_nwpu_captioning.ipynb` (repository root) | Jupyter notebook | 1 | 6.4 KB | Exact duplicate; the tracked copy lives in `notebooks/` |

None of these files were deleted — they remain intact in the local working directory.

## Size and LFS

- The largest tracked file is well under 50 KB.
- No file approaches GitHub's 50 MB warning or 100 MB hard limit.
- **Git LFS is not needed.**

## Secrets

A scan of all code/config/documentation files for tokens, API keys, passwords and private keys returned **no matches**. No `.env`, credential, key or certificate file is present in the project.

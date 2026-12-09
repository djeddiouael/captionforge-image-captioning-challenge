# Project status

Snapshot of what is implemented, what is verified, and what remains.

## Implemented and verified

| Area | Files | Verification |
|---|---|---|
| Metrics (CIDEr-D, BLEU-4, ROUGE-L) | `src/metrics.py` | `python scripts/check_metrics.py` |
| Dataset loading + split | `src/data.py` | included in the metrics check |
| Retrieval utilities | `src/retrieval.py` | `python scripts/check_retrieval.py` |
| Image encoders (RemoteCLIP / CLIP) | `src/embed.py` | import check; robust checkpoint loading + CUDA autocast |
| MBR reranking | `src/rerank.py` | `python scripts/check_rerank.py` |
| Zero-shot BLIP baseline | `scripts/eval_baseline.py` | script available; full run pending |
| End-to-end GPU pipeline | `scripts/run_gpu_pipeline.py` | `--stage check` validated on the real data layout; T4 run pending |
| Colab T4 notebook | `notebooks/CaptionForge_Colab_T4_Pipeline.ipynb` | ready to run (see `docs/COLAB_T4.md`) |

All three `check_*` scripts pass on CPU in seconds.

## Environment used during development

- Python 3.12
- PyTorch 2.15.0 (CPU only — no CUDA GPU available)
- transformers 5.22.2 (BLIP classes import and accept `max_new_tokens`)
- open_clip_torch 4.2.2 + timm 1.0.32 (`ViT-B-32` available, RemoteCLIP path viable)

## Execution status

The development machine is CPU-only with limited free RAM, and the BLIP-base weight
download was repeatedly interrupted (`model.safetensors` incomplete). The baseline and
the full pipeline have therefore **not yet been executed end-to-end locally**, and no
scores are reported for them here.

The code path is complete and validated up to model loading. The end-to-end pipeline is
packaged for a free **Colab T4** GPU, where the model weights, embeddings and captions can
be downloaded/generated and cached on Google Drive:

```bash
python scripts/run_gpu_pipeline.py --stage all --mode test --data-dir data --device cuda
```

See [`COLAB_T4.md`](COLAB_T4.md).

## Next steps

1. Run the T4 notebook: build the RemoteCLIP index, generate BLIP candidates, produce
   `submission.json`.
2. Run the 450-image validation ablation (baseline → +retrieval → +MBR) and record the
   scores against the official baseline (CIDEr-D 0.161 / BLEU-4 3.14 % / ROUGE-L 23.58 %).
3. Optionally fine-tune BLIP with LoRA if GPU resources become available.
4. Produce the final submission and the 2-page technical report (including a failure case).

## How to reproduce the checks

```bash
python scripts/check_metrics.py
python scripts/check_rerank.py
python scripts/check_retrieval.py
```

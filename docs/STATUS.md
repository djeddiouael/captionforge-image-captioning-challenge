# Project status

Snapshot of what is implemented, what is verified, and what remains.

## Implemented and verified

| Area | Files | Verification |
|---|---|---|
| Metrics (CIDEr-D, BLEU-4, ROUGE-L) | `src/metrics.py` | `python scripts/check_metrics.py` |
| Dataset loading + split | `src/data.py` | included in the metrics check |
| Retrieval utilities | `src/retrieval.py` | `python scripts/check_retrieval.py` |
| Image encoders (RemoteCLIP / CLIP) | `src/embed.py` | import check; model run pending |
| MBR reranking | `src/rerank.py` | `python scripts/check_rerank.py` |
| Zero-shot BLIP baseline | `scripts/eval_baseline.py` | script available; full run pending |

All three `check_*` scripts pass on CPU in seconds.

## Environment used during development

- Python 3.12
- PyTorch 2.15.0 (CPU only — no CUDA GPU available)
- transformers 5.22.2 (BLIP classes import and accept `max_new_tokens`)
- open_clip_torch 4.2.2 + timm 1.0.32 (`ViT-B-32` available, RemoteCLIP path viable)

## Known blocker

The BLIP-base weights download was repeatedly interrupted in the development environment
(`model.safetensors` incomplete, ~245 MB of ~990 MB). The zero-shot baseline has therefore
**not yet been executed end-to-end**, and no scores are reported for it.

This is an infrastructure issue, not a code issue: the code path was validated up to model
loading, and the metrics/data/reranking layers are fully tested.

## Next steps

1. Complete the BLIP weight download and run the 12-image smoke test, then the full 450-image
   validation split, to calibrate the local metrics against the official baseline
   (CIDEr-D 0.161 / BLEU-4 3.14 % / ROUGE-L 23.58 %).
2. Build the RemoteCLIP embedding index over the 4,500 training images.
3. Generate candidate pools (retrieved + generated) and run the MBR ablation:
   baseline → +retrieval → +MBR.
4. Optionally fine-tune BLIP with LoRA if GPU resources become available.
5. Produce the final submission and the 2-page technical report (including a failure case).

## How to reproduce the checks

```bash
python scripts/check_metrics.py
python scripts/check_rerank.py
python scripts/check_retrieval.py
```

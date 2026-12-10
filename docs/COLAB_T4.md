# Running CaptionForge on Google Colab (T4 GPU)

This guide runs the complete pipeline — **RemoteCLIP retrieval → BLIP candidates
→ MBR reranking → `submission.json`** — on a free Colab **T4** instance.

The entry point is [`scripts/run_gpu_pipeline.py`](../scripts/run_gpu_pipeline.py)
and the ready-to-run notebook is
[`notebooks/CaptionForge_Colab_T4_Pipeline.ipynb`](../notebooks/CaptionForge_Colab_T4_Pipeline.ipynb).

---

## 1. Data layout on Google Drive

The competition data is **not** in the repository. Put it next to the project on
Drive:

```
MyDrive/
└── CaptionForge/
    ├── data/
    │   ├── train_nwpu/
    │   │   ├── images/                 # NWPU_*.jpg (4,500)
    │   │   └── train_captions.json
    │   └── test_nwpu_images/           # 001.jpg … 100.jpg
    ├── models/                         # created automatically (HF cache)
    └── outputs/                        # created automatically (caches)
```

Zip archives are also accepted:

```
data/train_nwpu.zip
data/test_nwpu_images.zip
```

The pipeline auto-detects `data/train_nwpu` and `data/test_nwpu_images` (or their
zips) and prints exactly what it found. You can override the location with
`--data-dir`.

## 2. Open the notebook

1. Open [Google Colab](https://colab.research.google.com/).
2. `Runtime → Change runtime type → T4 GPU` and save.
3. Upload `notebooks/CaptionForge_Colab_T4_Pipeline.ipynb`
   (or open it from GitHub: `File → Open notebook → GitHub` and paste the
   repository URL).
4. Run the cells from top to bottom.

The notebook automatically:

- checks that CUDA/T4 is available;
- mounts Google Drive;
- clones or pulls the repository into `MyDrive/CaptionForge`;
- installs `transformers`, `open_clip_torch`, `timm`, `ftfy`, `tiktoken`;
- points `HF_HOME` to `CaptionForge/models/hf` so model weights survive a
  session restart;
- validates the data layout before any model is loaded.

## 3. Pipeline stages

The script is staged and cached, so an interrupted session can resume without
redoing finished work.

| Stage | Command | What it does | Typical T4 time |
|---|---|---|---|
| `check` | `--stage check` | resolves data paths, prints counts | seconds |
| `index` | `--stage index --mode test` | RemoteCLIP embeddings of 4,500 train + 100 test images | 5–10 min |
| `captions` | `--stage captions --mode test` | BLIP beam + sampled candidates for the 100 test images | 5–10 min |
| `rerank` | `--stage rerank --mode test` | kNN retrieval + candidate fusion + MBR → `submission.json` | 1–3 min |
| `all` | `--stage all --mode test` | all of the above | 15–25 min |

Run everything in one command:

```bash
python scripts/run_gpu_pipeline.py --stage all --mode test --data-dir data --device cuda
```

Or stage by stage (recommended on Colab, easier to resume):

```bash
python scripts/run_gpu_pipeline.py --stage index    --mode test --data-dir data --device cuda
python scripts/run_gpu_pipeline.py --stage captions --mode test --data-dir data --device cuda --num-samples 4
python scripts/run_gpu_pipeline.py --stage rerank   --mode test --data-dir data
```

### Validation ablation (for the report)

```bash
python scripts/run_gpu_pipeline.py --stage all --mode val --data-dir data \
    --device cuda --limit 450 --num-samples 2 --out outputs/val_predictions.json
```

This evaluates three systems on the 450 held-out training images:

| Key | System |
|---|---|
| `blip_zero_shot` | BLIP beam caption only |
| `retrieval_top1` | caption of the nearest RemoteCLIP neighbour |
| `captionforge_mbr` | retrieval + BLIP candidates reranked by CIDEr-D MBR |

The resulting `outputs/val_predictions.json` contains the scores and all
predictions.

## 4. Outputs

| File | Content |
|---|---|
| `submission.json` | 100 captions, keys `001.jpg … 100.jpg` (challenge format) |
| `outputs/submission_meta.json` | run configuration + candidate-pool statistics |
| `outputs/val_predictions.json` | validation ablation scores + predictions |
| `outputs/cache/emb_train_*.npz` | cached training gallery embeddings |
| `outputs/cache/emb_test_*.npz` | cached test embeddings |
| `outputs/cache/blip_test_*.json` | cached BLIP candidates (resumable) |

Everything lives on Drive, so it survives a Colab disconnect.

## 5. Resuming after a disconnect

Re-run the same cells. The script:

- reuses `outputs/cache/emb_*.npz` when the key list matches;
- reuses generated captions and only generates the missing images;
- saves the caption cache every 20 images.

Use `--force-index` or `--force-captions` to rebuild a cache on purpose.

## 6. Troubleshooting

| Symptom | Fix |
|---|---|
| `CUDA available: False` | `Runtime → Change runtime type → T4 GPU` |
| `could not find 'train_nwpu'` | check `CaptionForge/data/train_nwpu/images` + `train_captions.json`; or pass `--data-dir` |
| RemoteCLIP download is slow | keep `HF_HOME` on Drive; the next session reuses the weights |
| `out of memory` | lower `--batch-size` (e.g. 32) |
| Drive disconnects mid-run | re-run the same cell; caches resume |
| BLIP cache signature changed | normal after changing `--num-beams`, `--num-samples`, `--prompt`; captions are regenerated |

## 7. Notes

- `--device auto` selects CUDA when available, CPU otherwise.
- BLIP runs in `float16` on GPU; RemoteCLIP uses CUDA autocast.
- The default retrieval backend is **RemoteCLIP ViT-B-32** (`open_clip`).
  Use `--backend clip` for the generic `openai/clip-vit-base-patch32` fallback.
- MBR uses **CIDEr-D** by default; `--metric bleu` and `--metric rouge` are
  available for the ablation.
- **`--arch ViT-L-14`** switches RemoteCLIP to the stronger large backbone used
  by the top teams (default is `ViT-B-32`).
- **`--num-crops N --crop-scale S`** enables multi-view inference: the full image
  plus `N` overlapping corner crops (e.g. `--num-crops 4 --crop-scale 0.75`).
- **`--clip-weight W`** blends the MBR score with CLIPScore(image, candidate)
  (`0` = pure MBR).
- **`--external-captions FILE.json`** fuses candidate captions from an earlier
  run (submission-style `{key: caption}`, `{key: [caps]}`, or BLIP cache) into the
  MBR pool.

## 8. Top-1 winning recipe

The strongest configuration on the leaderboard combines everything:

```
BLIP fine-tuné  +  RemoteCLIP ViT-L-14 kNN  +  multi-view (full + 4 crops)
                +  CIDEr-D retrieval-consensus MBR  +  CLIPScore
```

The ready-to-run notebook is
[`notebooks/CaptionForge_Top1_Colab.ipynb`](../notebooks/CaptionForge_Top1_Colab.ipynb).
Equivalent command sequence:

```bash
# 1) Fine-tune BLIP (or reuse an existing fine-tuned checkpoint)
python scripts/finetune_blip.py --data-dir data --output-dir models/blip-nwpu-finetuned \
    --epochs 3 --batch-size 8 --grad-accum 2 --lr 5e-5 --use-lora
# -> use models/blip-nwpu-finetuned/merged (the script merges the LoRA adapter)

# 2) RemoteCLIP ViT-L-14 index (train gallery + test queries)
python scripts/run_gpu_pipeline.py --stage index --mode test --data-dir data --device cuda \
    --backend remoteclip --arch ViT-L-14

# 3) Multi-view candidates with the fine-tuned BLIP
python scripts/run_gpu_pipeline.py --stage captions --mode test --data-dir data --device cuda \
    --model-id models/blip-nwpu-finetuned/merged \
    --num-beams 5 --num-samples 6 --num-crops 4 --crop-scale 0.75 --force-captions

# 4) Retrieval-consensus CIDEr-D MBR + CLIPScore -> submission.json
python scripts/run_gpu_pipeline.py --stage rerank --mode test --data-dir data --device cuda \
    --backend remoteclip --arch ViT-L-14 --model-id models/blip-nwpu-finetuned/merged \
    --top-k 15 --per-neighbor 2 --metric cider --clip-weight 0.2 --length-penalty 0.1 \
    --out submission.json
```

Add `--external-captions outputs/candidates_1801.json` to step 4 to fuse extra
candidates (e.g. multi-view / likelihood outputs from an earlier experiment).

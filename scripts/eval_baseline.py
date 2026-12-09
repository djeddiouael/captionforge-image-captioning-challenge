"""Zero-shot BLIP captioning for Track 3, with local evaluation.

This is the *calibration* baseline: it reproduces the official CPU baseline
(Salesforce/blip-image-captioning-base, greedy decoding) so we can check that
``src/metrics.py`` lands near the leaderboard numbers (CIDEr-D ~0.161,
BLEU-4 ~3.14%, ROUGE-L ~23.58%) before building improvements.

Examples
--------
# quick smoke test on 12 validation images
python scripts/eval_baseline.py --split val --limit 12 --out outputs/smoke.json

# full validation split (450 images), the honest local reference
python scripts/eval_baseline.py --split val --out outputs/baseline_val.json

# generate the real submission for the 100 test images (no references)
python scripts/eval_baseline.py --split test --out submission.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402
from transformers import BlipForConditionalGeneration, BlipProcessor  # noqa: E402

from src.data import CaptionDataset, train_val_split  # noqa: E402
from src.metrics import evaluate  # noqa: E402

MODEL_ID = "Salesforce/blip-image-captioning-base"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["val", "train", "test"], default="val")
    p.add_argument("--limit", type=int, default=0, help="0 = all images")
    p.add_argument("--beam", type=int, default=1, help="num_beams (1 = greedy)")
    p.add_argument("--max-new-tokens", type=int, default=35)
    p.add_argument("--min-length", type=int, default=5)
    p.add_argument("--prompt", type=str, default="", help="optional caption prefix")
    p.add_argument("--val-frac", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", type=str, default="outputs/baseline.json")
    p.add_argument("--model-id", type=str, default=MODEL_ID)
    return p.parse_args()


def build_keys(args: argparse.Namespace):
    """Return (dataset, keys, references_or_None)."""
    if args.split == "test":
        ds = CaptionDataset(ROOT / "test_nwpu_images", kind="test")
        return ds, ds.keys(), None

    ds = CaptionDataset(ROOT / "train_nwpu", kind="train")
    all_keys = ds.keys()
    if args.split == "train":
        keys = all_keys
    else:
        _, keys = train_val_split(all_keys, val_frac=args.val_frac, seed=args.seed)
    if args.limit > 0:
        keys = keys[: args.limit]
    refs = {k: ds.captions(k) for k in keys}
    return ds, keys, refs


@torch.no_grad()
def main() -> None:
    args = parse_args()
    torch.set_num_threads(max(1, (os.cpu_count() or 4)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} | threads={torch.get_num_threads()} | model={args.model_id}")

    ds, keys, refs = build_keys(args)
    print(f"split={args.split} | images={len(keys)} | beam={args.beam}")

    t0 = time.time()
    processor = BlipProcessor.from_pretrained(args.model_id)
    model = BlipForConditionalGeneration.from_pretrained(args.model_id).to(device)
    model.eval()
    print(f"model loaded in {time.time() - t0:.1f}s")

    predictions: dict[str, str] = {}
    t0 = time.time()
    for key in tqdm(keys, desc="captioning", unit="img"):
        image = ds.image(key)
        if args.prompt:
            inputs = processor(images=image, text=args.prompt, return_tensors="pt").to(device)
        else:
            inputs = processor(images=image, return_tensors="pt").to(device)
        out = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            min_length=args.min_length,
            num_beams=args.beam,
        )
        text = processor.decode(out[0], skip_special_tokens=True).strip()
        predictions[key] = text or "a remote sensing aerial image ."

    elapsed = time.time() - t0
    print(f"generated {len(predictions)} captions in {elapsed:.1f}s "
          f"({elapsed / max(1, len(predictions)):.2f}s/img)")

    scores = None
    if refs is not None:
        scores = evaluate(predictions, refs)
        print("scores:", {k: round(v, 4) for k, v in scores.items()})
        print("  target baseline -> CIDEr-D 0.161 | BLEU-4 3.14 | ROUGE-L 23.58")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "meta": {
            "model": args.model_id,
            "split": args.split,
            "n_images": len(predictions),
            "beam": args.beam,
            "max_new_tokens": args.max_new_tokens,
            "prompt": args.prompt,
            "seconds": round(elapsed, 2),
            "sec_per_image": round(elapsed / max(1, len(predictions)), 3),
        },
        "scores": scores,
        "predictions": predictions,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"saved -> {out_path}")


if __name__ == "__main__":
    main()

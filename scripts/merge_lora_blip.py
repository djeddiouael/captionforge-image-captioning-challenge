"""Merge a BLIP LoRA adapter into the base model for standalone inference.

If you trained with ``--use-lora``, the saved folder usually contains only the
adapter (``adapter_config.json`` + adapter weights). Loading that folder with
``BlipForConditionalGeneration.from_pretrained`` silently ignores the adapter
and gives you the *base* model (no fine-tuning gain). This script merges the
adapter into the base weights and writes a normal, self-contained model.

Usage
-----
python scripts/merge_lora_blip.py \
    --base Salesforce/blip-image-captioning-base \
    --adapter models/blip-nwpu-finetuned/best \
    --out models/blip-nwpu-finetuned/merged
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="Salesforce/blip-image-captioning-base")
    ap.add_argument(
        "--adapter",
        required=True,
        help="folder saved by PeftModel.save_pretrained (has adapter_config.json)",
    )
    ap.add_argument("--out", required=True, help="where to write the merged model")
    args = ap.parse_args()

    adapter_dir = Path(args.adapter)
    if not (adapter_dir / "adapter_config.json").exists():
        # Try to locate an adapter inside a nested subfolder.
        hits = list(adapter_dir.rglob("adapter_config.json"))
        if not hits:
            raise FileNotFoundError(
                f"no adapter_config.json under {adapter_dir}. "
                "This looks like a full (already merged) model; use it directly."
            )
        adapter_dir = hits[0].parent
        print(f"[merge] found adapter in {adapter_dir}")

    try:
        from peft import PeftModel
    except ImportError as exc:  # pragma: no cover
        raise ImportError("install peft first: pip install peft") from exc

    from transformers import BlipForConditionalGeneration, BlipProcessor

    print(f"[merge] base   = {args.base}")
    print(f"[merge] adapter= {adapter_dir}")
    base = BlipForConditionalGeneration.from_pretrained(args.base)
    model = PeftModel.from_pretrained(base, str(adapter_dir))
    model = model.merge_and_unload()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir)
    BlipProcessor.from_pretrained(args.base).save_pretrained(out_dir)
    print(f"[merge] merged model -> {out_dir}")
    print(f"[merge] use: --model-id {out_dir}")


if __name__ == "__main__":
    main()

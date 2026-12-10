"""Fine-tune BLIP on NWPU-Captions (Track 3).

This is the main lever for closing the gap with fine-tuned baselines.
Designed for a free Colab T4 (16 GB). Uses fp16 + gradient accumulation.
Optionally uses LoRA if ``peft`` is installed; otherwise full fine-tuning.

Examples
--------
# quick smoke (1 batch) to verify it runs
python scripts/finetune_blip.py --data-dir data --epochs 1 --limit 64 --batch-size 4

# recommended on T4 (LoRA, ~20-30 min/epoch on 22500 samples)
python scripts/finetune_blip.py --data-dir data --epochs 3 --batch-size 8 --grad-accum 2 --lr 5e-5 --use-lora

# full fine-tune (a bit heavier but still fits T4)
python scripts/finetune_blip.py --data-dir data --epochs 2 --batch-size 4 --grad-accum 4 --lr 2e-5
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from src.data import CaptionDataset, train_val_split


class NWPUCaptionTrainDataset(Dataset):
    """(image, caption) pairs for training. Expands 5 captions per image."""

    def __init__(self, ds: CaptionDataset, keys: list[str], processor, max_length: int = 40):
        self.ds = ds
        self.processor = processor
        self.max_length = max_length
        self.samples: list[tuple[str, str]] = []
        for key in keys:
            for cap in ds.captions(key):
                self.samples.append((key, cap))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        key, caption = self.samples[idx]
        image = self.ds.image(key)
        encoding = self.processor(
            images=image,
            text=caption,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        # squeeze batch dim added by processor
        item = {k: v.squeeze(0) for k, v in encoding.items()}
        labels = item["input_ids"].clone()
        pad = self.processor.tokenizer.pad_token_id
        labels[labels == pad] = -100
        item["labels"] = labels
        return item


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def maybe_apply_lora(model, args):
    if not args.use_lora:
        print("[finetune] full fine-tuning (no LoRA)")
        return model
    try:
        from peft import LoraConfig, get_peft_model, TaskType
    except ImportError:
        print("[finetune] peft not installed -> falling back to full fine-tuning")
        print("           install with: pip install peft")
        return model

    # Target BLIP text decoder attention projections; vision encoder can be left frozen.
    target_modules = ["query", "value", "q_proj", "v_proj"]
    config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        target_modules=target_modules,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


@torch.no_grad()
def eval_loss(model, loader, device, use_amp: bool) -> float:
    model.eval()
    total = 0.0
    n = 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            out = model(**batch)
        total += float(out.loss.item()) * batch["input_ids"].size(0)
        n += batch["input_ids"].size(0)
    model.train()
    return total / max(1, n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--model-id", default="Salesforce/blip-image-captioning-base")
    ap.add_argument("--output-dir", default="models/blip-nwpu-finetuned")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-length", type=int, default=40)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--limit", type=int, default=0, help="limit train images (0=all)")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--use-lora", action="store_true")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--save-every", type=int, default=1, help="save checkpoint every N epochs")
    args = ap.parse_args()

    set_seed(args.seed)
    device = resolve_device(args.device)
    use_amp = device.type == "cuda"
    print(f"[finetune] device={device} amp={use_amp} model={args.model_id}")

    from transformers import BlipForConditionalGeneration, BlipProcessor

    processor = BlipProcessor.from_pretrained(args.model_id)
    model = BlipForConditionalGeneration.from_pretrained(args.model_id)
    model = maybe_apply_lora(model, args)
    model.to(device)
    model.train()

    # data
    data_dir = Path(args.data_dir)
    # resolve train root (supports folder or zip, like the rest of the project)
    train_root = None
    for c in [data_dir / "train_nwpu", data_dir / "train_nwpu.zip", ROOT / "train_nwpu"]:
        if c.exists():
            train_root = c
            break
    if train_root is None:
        # fallback: glob
        hits = list(data_dir.glob("**/train_nwpu")) + list(data_dir.glob("**/train_nwpu.zip"))
        if hits:
            train_root = hits[0]
    if train_root is None:
        raise FileNotFoundError(f"train_nwpu not found under {data_dir}")

    ds = CaptionDataset(train_root, kind="train")
    all_keys = ds.keys()
    train_keys, val_keys = train_val_split(all_keys, val_frac=args.val_frac, seed=args.seed)
    if args.limit:
        train_keys = train_keys[: args.limit]
        val_keys = val_keys[: max(16, args.limit // 10)]
    print(f"[finetune] train images={len(train_keys)} val images={len(val_keys)} (x5 captions each)")

    train_ds = NWPUCaptionTrainDataset(ds, train_keys, processor, max_length=args.max_length)
    val_ds = NWPUCaptionTrainDataset(ds, val_keys, processor, max_length=args.max_length)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=use_amp)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers, pin_memory=use_amp)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step) / max(1, warmup_steps)
        progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    global_step = 0
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        optimizer.zero_grad(set_to_none=True)
        pbar = tqdm(train_loader, desc=f"epoch {epoch}/{args.epochs}", unit="batch")
        for i, batch in enumerate(pbar, start=1):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                out = model(**batch)
                loss = out.loss / args.grad_accum
            scaler.scale(loss).backward()
            running += float(out.loss.item())

            if i % args.grad_accum == 0 or i == len(train_loader):
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

            if i % 50 == 0:
                pbar.set_postfix(loss=f"{running / i:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        train_loss = running / max(1, len(train_loader))
        val_loss = eval_loss(model, val_loader, device, use_amp)
        print(f"[epoch {epoch}] train_loss={train_loss:.4f} val_loss={val_loss:.4f} step={global_step}")

        # save epoch checkpoint
        epoch_dir = out_dir / f"epoch-{epoch}"
        epoch_dir.mkdir(parents=True, exist_ok=True)
        save_model = model.module if hasattr(model, "module") else model
        # if peft, save adapter; also save full merged for easy inference
        try:
            save_model.save_pretrained(epoch_dir)
            processor.save_pretrained(epoch_dir)
        except Exception:
            # peft model: save adapter then merged
            save_model.save_pretrained(epoch_dir)
            processor.save_pretrained(epoch_dir)
        meta = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "global_step": global_step,
            "args": vars(args),
        }
        (epoch_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        if val_loss < best_val:
            best_val = val_loss
            best_dir = out_dir / "best"
            best_dir.mkdir(parents=True, exist_ok=True)
            save_model.save_pretrained(best_dir)
            processor.save_pretrained(best_dir)
            (best_dir / "train_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
            print(f"  -> new best saved to {best_dir}")

    # also save final as "latest"
    latest = out_dir / "latest"
    latest.mkdir(parents=True, exist_ok=True)
    save_model = model.module if hasattr(model, "module") else model
    save_model.save_pretrained(latest)
    processor.save_pretrained(latest)

    # ------------------------------------------------------------------ #
    # Produce a *standalone* model for inference.
    # Full fine-tune: `best/` and `latest/` already contain full weights.
    # LoRA: those folders only contain the adapter, which
    #       BlipForConditionalGeneration.from_pretrained IGNORES -> base model.
    #       Merge the adapter into the base weights so inference actually
    #       uses the fine-tuning.
    # ------------------------------------------------------------------ #
    use_dir = out_dir / "best"
    if not use_dir.exists():
        use_dir = latest

    if args.use_lora:
        try:
            from peft import PeftModel
            from transformers import BlipForConditionalGeneration

            print("[finetune] merging LoRA adapter into base weights for inference ...")
            base = BlipForConditionalGeneration.from_pretrained(args.model_id)
            merged = PeftModel.from_pretrained(base, str(use_dir)).merge_and_unload()
            merged_dir = out_dir / "merged"
            merged_dir.mkdir(parents=True, exist_ok=True)
            merged.save_pretrained(merged_dir)
            processor.save_pretrained(merged_dir)
            use_dir = merged_dir
            print(f"[finetune] merged model -> {merged_dir}")
        except Exception as exc:  # pragma: no cover - best effort
            print("[finetune] WARNING: automatic LoRA merge failed:", exc)
            print("[finetune] run: python scripts/merge_lora_blip.py "
                  f"--adapter {use_dir} --out {out_dir / 'merged'}")

    print(f"[finetune] done in {(time.time()-started)/60:.1f} min. best_val={best_val:.4f}")
    print(f"[finetune] USE THIS MODEL -> --model-id {use_dir}")


if __name__ == "__main__":
    main()

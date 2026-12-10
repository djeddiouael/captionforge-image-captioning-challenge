"""End-to-end GPU pipeline for CaptionForge (Track 3, NWPU-Captions).

Designed to run on a free Google Colab **T4** instance, but works on any
CUDA/CPU machine. It is deliberately staged and cached, because Colab sessions
can be interrupted:

    index     RemoteCLIP (or CLIP) embeddings for the training gallery + queries
    captions  zero-shot BLIP candidates (beam search + optional sampling)
    rerank    visual retrieval + candidate fusion + MBR (CIDEr-D)
    all       index -> captions -> rerank
    check     resolve data paths and print a summary (no model is loaded)

Every heavy artefact is cached under ``outputs/cache/`` and can be reused
across sessions (especially useful when the project lives on Google Drive).

Examples
--------
# validate the data layout without downloading any model
python scripts/run_gpu_pipeline.py --stage check --data-dir data

# full test submission (100 images)
python scripts/run_gpu_pipeline.py --stage all --mode test --data-dir data

# validation ablation on the 450 held-out training images
python scripts/run_gpu_pipeline.py --stage all --mode val --data-dir data --limit 450
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from src.data import CaptionDataset, train_val_split  # noqa: E402
from src.metrics import evaluate  # noqa: E402
from src.rerank import fuse_candidates, select_mbr, select_mbr_plus_clip  # noqa: E402
from src.retrieval import (  # noqa: E402
    knn_search,
    load_embeddings,
    neighbor_captions,
    save_embeddings,
)

TRAIN_DIRNAME = "train_nwpu"
TEST_DIRNAME = "test_nwpu_images"

GENERIC_REFS = [
    "a remote sensing aerial image .",
    "an aerial view of a scene .",
    "a satellite image of the ground .",
]


# --------------------------------------------------------------------------- #
# small utilities
# --------------------------------------------------------------------------- #
def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "-", value).strip("-")
    return cleaned or "model"


def resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:  # pragma: no cover - torch is a hard dependency in practice
        return "cpu"


def _candidate_paths(base: Path, name: str) -> list[Path]:
    return [
        base / name,
        base / f"{name}.zip",
        base / "data" / name,
        base / "data" / f"{name}.zip",
        ROOT / name,
        ROOT / f"{name}.zip",
    ]


def resolve_dataset(data_dir: Path, name: str) -> Path:
    """Find ``train_nwpu`` / ``test_nwpu_images`` (folder or zip)."""
    seen: set[Path] = set()
    for candidate in _candidate_paths(data_dir, name):
        candidate = candidate.resolve()
        if candidate in seen:
            continue
        seen.add(candidate)
        if candidate.exists():
            return candidate

    patterns = [
        name,
        f"{name}.zip",
        f"*/{name}",
        f"*/{name}.zip",
        f"*/*/{name}",
        f"*/*/{name}.zip",
    ]
    for pattern in patterns:
        hits = sorted(data_dir.glob(pattern))
        if hits:
            return hits[0].resolve()

    raise FileNotFoundError(
        f"could not find {name!r} (or {name}.zip) below {data_dir}. "
        "Expected a layout such as data/train_nwpu/images + train_captions.json "
        "and data/test_nwpu_images/001.jpg ... 100.jpg."
    )


def cache_tag(args: argparse.Namespace) -> str:
    if args.backend == "remoteclip":
        return f"remoteclip-{safe_name(args.arch)}"
    return f"clip-{safe_name(args.clip_model)}"


def _encoder_kwargs(args: argparse.Namespace) -> dict:
    if args.backend == "remoteclip":
        return {"arch": args.arch}
    return {"model_id": args.clip_model}


# --------------------------------------------------------------------------- #
# dataset / split handling
# --------------------------------------------------------------------------- #
def load_datasets(args: argparse.Namespace):
    """Return ``(train_ds, target_ds, gallery_keys, query_keys, references)``.

    ``gallery_keys`` are the training images used for retrieval.
    ``target_ds`` is the dataset that provides the query images.
    ``references`` is ``None`` for the hidden test set.
    """
    train_root = resolve_dataset(args.data_dir_path, TRAIN_DIRNAME)
    train_ds = CaptionDataset(train_root, kind="train")
    all_train_keys = train_ds.keys()

    if args.mode == "test":
        test_root = resolve_dataset(args.data_dir_path, TEST_DIRNAME)
        test_ds = CaptionDataset(test_root, kind="test")
        query_keys = test_ds.keys()
        if args.limit:
            query_keys = query_keys[: args.limit]
        return train_ds, test_ds, all_train_keys, query_keys, None

    train_keys, val_keys = train_val_split(
        all_train_keys, val_frac=args.val_frac, seed=args.seed
    )
    if args.limit:
        val_keys = val_keys[: args.limit]
    references = {key: train_ds.captions(key) for key in val_keys}
    return train_ds, train_ds, train_keys, val_keys, references


# --------------------------------------------------------------------------- #
# stage: index
# --------------------------------------------------------------------------- #
def _ensure_embeddings(
    dataset: CaptionDataset,
    cache_path: Path,
    args: argparse.Namespace,
) -> tuple[list[str], np.ndarray]:
    if cache_path.exists() and not args.force_index:
        keys, vectors = load_embeddings(cache_path)
        if list(keys) == list(dataset.keys()):
            log(f"reusing embeddings {cache_path} ({vectors.shape[0]} x {vectors.shape[1]})")
            return keys, vectors
        log(f"cache key mismatch in {cache_path} -> rebuilding")

    from src.embed import encode_dataset, get_encoder

    log(f"loading {args.backend} encoder on {args.device}")
    encoder = get_encoder(
        args.backend,
        device=args.device,
        batch_size=args.batch_size,
        **_encoder_kwargs(args),
    )
    started = time.time()
    keys, vectors = encode_dataset(
        dataset, encoder, batch_size=args.batch_size, progress=True
    )
    save_embeddings(cache_path, keys, vectors)
    log(
        f"encoded {len(keys)} images in {time.time() - started:.1f}s -> {cache_path}"
    )
    return keys, vectors


def run_index(args: argparse.Namespace) -> None:
    train_ds, target_ds, _, query_keys, _ = load_datasets(args)
    cache_dir = args.output_dir_path / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    train_cache = cache_dir / f"emb_train_{cache_tag(args)}.npz"
    _ensure_embeddings(train_ds, train_cache, args)

    if args.mode == "test":
        test_cache = cache_dir / f"emb_test_{cache_tag(args)}.npz"
        _ensure_embeddings(target_ds, test_cache, args)

    log(f"index ready | gallery={len(train_ds)} | queries={len(query_keys)}")


# --------------------------------------------------------------------------- #
# stage: captions
# --------------------------------------------------------------------------- #
def _caption_cache_path(args: argparse.Namespace) -> Path:
    return (
        args.output_dir_path
        / "cache"
        / f"blip_{args.mode}_{safe_name(args.model_id)}.json"
    )


def _caption_signature(args: argparse.Namespace) -> dict:
    return {
        "model_id": args.model_id,
        "num_beams": args.num_beams,
        "num_samples": args.num_samples,
        "max_new_tokens": args.max_new_tokens,
        "min_length": args.min_length,
        "prompt": args.prompt,
        "num_crops": args.num_crops,
        "crop_scale": args.crop_scale,
    }


def _load_blip(args: argparse.Namespace):
    import torch
    from transformers import BlipForConditionalGeneration, BlipProcessor

    log(f"loading BLIP {args.model_id} on {args.device}")
    processor = BlipProcessor.from_pretrained(args.model_id)
    dtype = torch.float16 if args.device.startswith("cuda") else torch.float32
    try:
        model = BlipForConditionalGeneration.from_pretrained(
            args.model_id, dtype=dtype
        )
    except (TypeError, ValueError):
        model = BlipForConditionalGeneration.from_pretrained(
            args.model_id, torch_dtype=dtype
        )
    return processor, model.to(args.device).eval()


def _generate_batch(processor, model, image, args, sample: bool) -> list[str]:
    import torch

    kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "min_length": args.min_length,
    }
    if args.prompt:
        inputs = processor(images=image, text=args.prompt, return_tensors="pt")
    else:
        inputs = processor(images=image, return_tensors="pt")
    inputs = {key: value.to(args.device) for key, value in inputs.items()}
    if args.device.startswith("cuda"):
        inputs["pixel_values"] = inputs["pixel_values"].to(torch.float16)

    if sample:
        kwargs.update(
            do_sample=True,
            top_p=0.9,
            temperature=0.9,
            num_return_sequences=args.num_samples,
        )
    else:
        kwargs.update(num_beams=args.num_beams, num_return_sequences=1)

    with torch.inference_mode():
        output = model.generate(**inputs, **kwargs)
    return [
        processor.decode(row, skip_special_tokens=True).strip() for row in output
    ]


def _crop_views(image, num_crops: int, scale: float) -> list:
    """Return ``[full, crop1, ...]`` PIL images for multi-view inference.

    Corner crops with an overlap (``scale`` of the original size) let the
    captioner see small objects that are cut off in the full-image view. This
    is the "Full Image + 4 Crops" trick that boosted the leaderboard score.
    """
    if num_crops <= 0:
        return [image]
    width, height = image.size
    crop_w = max(1, int(round(width * scale)))
    crop_h = max(1, int(round(height * scale)))
    anchors = [
        (0, 0),                       # top-left
        (width - crop_w, 0),          # top-right
        (0, height - crop_h),         # bottom-left
        (width - crop_w, height - crop_h),  # bottom-right
        ((width - crop_w) // 2, (height - crop_h) // 2),  # center
    ]
    views = [image]
    for x, y in anchors[:num_crops]:
        views.append(image.crop((x, y, x + crop_w, y + crop_h)))
    return views


def _load_external_candidates(path: str | Path) -> dict[str, list[str]]:
    """Load extra candidate captions from a JSON file.

    Accepts several shapes so any earlier experiment can be fused in:

    * ``{"001.jpg": "a caption"}``
    * ``{"001.jpg": ["cap A", "cap B"]}``
    * ``{"001.jpg": {"beam": ..., "samples": [...], "candidates": [...]}}``
    * ``{"predictions": {key: caption}}`` (submission-style wrapper)
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(payload, dict) and isinstance(payload.get("predictions"), dict):
        payload = payload["predictions"]

    out: dict[str, list[str]] = {}
    for key, value in payload.items():
        caps: list[str] = []
        if isinstance(value, str):
            caps = [value]
        elif isinstance(value, (list, tuple)):
            caps = [str(item) for item in value if item]
        elif isinstance(value, dict):
            if value.get("beam"):
                caps.append(str(value["beam"]))
            for field in ("samples", "candidates"):
                caps.extend(str(item) for item in (value.get(field) or []) if item)
        out[str(key)] = [cap for cap in caps if cap and cap.strip()]
    return out


def _save_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run_captions(args: argparse.Namespace) -> None:
    from tqdm import tqdm

    _, target_ds, _, query_keys, _ = load_datasets(args)
    cache_path = _caption_cache_path(args)
    signature = _caption_signature(args)

    payload = {"signature": signature, "captions": {}}
    if cache_path.exists() and not args.force_captions:
        try:
            existing = json.loads(cache_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            existing = {}
        if existing.get("signature") == signature:
            payload = existing
            log(f"reusing BLIP cache {cache_path}")
        else:
            log("BLIP cache signature changed -> regenerating all captions")

    captions: dict[str, dict] = payload.setdefault("captions", {})
    missing = [key for key in query_keys if key not in captions]
    if not missing:
        log(f"all {len(query_keys)} captions already cached")
        return

    if args.device.startswith("cuda"):
        import torch

        torch.cuda.empty_cache()

    processor, model = _load_blip(args)
    started = time.time()
    for step, key in enumerate(tqdm(missing, desc="BLIP", unit="img"), start=1):
        image = target_ds.image(key)
        views = _crop_views(image, args.num_crops, args.crop_scale)
        beam_caption = ""
        all_samples: list[str] = []
        candidates: list[str] = []
        for view_index, view in enumerate(views):
            beam = _generate_batch(processor, model, view, args, sample=False)
            if view_index == 0:
                beam_caption = next((item for item in beam if item), "")
            samples = (
                _generate_batch(processor, model, view, args, sample=True)
                if args.num_samples > 0
                else []
            )
            all_samples.extend(item for item in samples if item)
            candidates = fuse_candidates(candidates, beam, samples)
        if not beam_caption:
            beam_caption = candidates[0] if candidates else "a remote sensing aerial image ."
        candidates = fuse_candidates([beam_caption], candidates) or [beam_caption]
        captions[key] = {
            "beam": beam_caption,
            "samples": all_samples,
            "candidates": candidates,
            "views": len(views),
        }

        if step % args.checkpoint_every == 0:
            _save_json(cache_path, payload)

    _save_json(cache_path, payload)
    log(
        f"generated {len(missing)} captions in {time.time() - started:.1f}s "
        f"({(time.time() - started) / max(1, len(missing)):.2f}s/img) -> {cache_path}"
    )


# --------------------------------------------------------------------------- #
# stage: rerank / submission
# --------------------------------------------------------------------------- #
def _ensure_refs(refs: Sequence[str], minimum: int = 2) -> list[str]:
    out = fuse_candidates(refs)
    for fallback in GENERIC_REFS:
        if len(out) >= minimum:
            break
        if fallback not in out:
            out.append(fallback)
    return out


def _load_index(cache_path: Path) -> tuple[dict[str, int], np.ndarray]:
    keys, vectors = load_embeddings(cache_path)
    return {key: index for index, key in enumerate(keys)}, vectors


def _stack(vectors: np.ndarray, positions: dict[str, int], keys: Sequence[str]) -> np.ndarray:
    missing = [key for key in keys if key not in positions]
    if missing:
        raise KeyError(f"missing {len(missing)} embeddings, e.g. {missing[:3]}")
    return np.stack([vectors[positions[key]] for key in keys])


def _validate_submission(predictions: dict[str, str], allow_any_keys: bool) -> None:
    if len(predictions) != 100:
        raise ValueError(f"expected 100 test captions, got {len(predictions)}")
    empty = [key for key, value in predictions.items() if not value or not value.strip()]
    if empty:
        raise ValueError(f"{len(empty)} empty captions, e.g. {empty[:3]}")
    expected = {f"{index:03d}.jpg" for index in range(1, 101)}
    actual = set(predictions)
    if actual != expected:
        message = (
            "test keys do not match 001.jpg ... 100.jpg "
            f"(missing={sorted(expected - actual)[:5]}, extra={sorted(actual - expected)[:5]})"
        )
        if allow_any_keys:
            log("WARNING: " + message)
        else:
            raise ValueError(message + " -- pass --allow-any-keys to override")


def run_rerank(args: argparse.Namespace) -> None:
    from tqdm import tqdm

    train_ds, target_ds, gallery_keys, query_keys, references = load_datasets(args)
    cache_dir = args.output_dir_path / "cache"

    train_positions, train_vectors = _load_index(
        cache_dir / f"emb_train_{cache_tag(args)}.npz"
    )
    gallery_vectors = _stack(train_vectors, train_positions, gallery_keys)

    if args.mode == "test":
        query_positions, query_vectors_all = _load_index(
            cache_dir / f"emb_test_{cache_tag(args)}.npz"
        )
        query_vectors = _stack(query_vectors_all, query_positions, query_keys)
    else:
        query_vectors = _stack(train_vectors, train_positions, query_keys)

    caption_path = _caption_cache_path(args)
    if not caption_path.exists():
        raise FileNotFoundError(
            f"missing BLIP cache {caption_path}; run --stage captions first"
        )
    caption_payload = json.loads(caption_path.read_text(encoding="utf-8"))
    captions = caption_payload["captions"]
    missing = [key for key in query_keys if key not in captions]
    if missing:
        raise KeyError(
            f"{len(missing)} query keys missing from {caption_path}; "
            "run --stage captions (or --force-captions)"
        )

    log(f"retrieving top-{args.top_k} neighbours for {len(query_keys)} queries")
    neighbors = knn_search(
        query_vectors, gallery_vectors, gallery_keys, k=args.top_k
    )
    retrieved = neighbor_captions(
        neighbors, train_ds.all_captions(), per_neighbor=args.per_neighbor
    )

    external: dict[str, list[str]] = {}
    if args.external_captions:
        external = _load_external_candidates(args.external_captions)
        log(f"loaded external candidates for {len(external)} keys from {args.external_captions}")

    pools: dict[str, list[str]] = {}
    pseudo_refs: dict[str, list[str]] = {}
    baseline: dict[str, str] = {}
    retrieval_only: dict[str, str] = {}
    for index, key in enumerate(query_keys):
        generated = captions[key]
        pools[key] = fuse_candidates(
            generated["candidates"], retrieved[index], external.get(key, [])
        )
        pseudo_refs[key] = _ensure_refs(retrieved[index])
        baseline[key] = generated["beam"] or generated["candidates"][0]
        retrieval_only[key] = (
            retrieved[index][0] if retrieved[index] else baseline[key]
        )

    final: dict[str, str] = {}
    started = time.time()
    clip_encoder = None
    if args.clip_weight > 0:
        from src.embed import get_encoder
        log(f"loading encoder for CLIPScore (weight={args.clip_weight})")
        clip_encoder = get_encoder(
            args.backend, device=args.device, batch_size=args.batch_size, **_encoder_kwargs(args)
        )

    for qi, key in enumerate(tqdm(query_keys, desc=f"MBR[{args.metric}]", unit="img")):
        if clip_encoder is not None:
            cands = fuse_candidates(pools[key])
            text_vecs = clip_encoder.encode_texts(cands)
            best, _ = select_mbr_plus_clip(
                cands,
                pseudo_refs[key],
                image_vec=query_vectors[qi],
                text_vecs=text_vecs,
                metric=args.metric,
                clip_weight=args.clip_weight,
                length_penalty=args.length_penalty,
            )
        else:
            best, _ = select_mbr(
                pools[key],
                pseudo_refs[key],
                metric=args.metric,
                length_penalty=args.length_penalty,
            )
        final[key] = best
    elapsed = time.time() - started

    meta = {
        "mode": args.mode,
        "device": args.device,
        "backend": args.backend,
        "arch": args.arch if args.backend == "remoteclip" else args.clip_model,
        "captioner": args.model_id,
        "top_k": args.top_k,
        "per_neighbor": args.per_neighbor,
        "num_beams": args.num_beams,
        "num_samples": args.num_samples,
        "metric": args.metric,
        "length_penalty": args.length_penalty,
        "clip_weight": args.clip_weight,
        "num_crops": args.num_crops,
        "external_captions": args.external_captions,
        "n_images": len(final),
        "seconds": round(elapsed, 2),
    }

    if references is not None:
        scores = {
            "blip_zero_shot": evaluate(baseline, references),
            "retrieval_top1": evaluate(retrieval_only, references),
            "captionforge_mbr": evaluate(final, references),
        }
        payload = {"meta": meta, "ablation": scores, "predictions": final}
        out_path = (
            Path(args.out)
            if args.out
            else args.output_dir_path / "val_predictions.json"
        )
        _save_json(out_path, payload)
        log(f"saved validation predictions -> {out_path}")
        for name, values in scores.items():
            print(
                f"  {name:18s} CIDEr-D={values['CIDEr-D']:.4f} "
                f"BLEU-4={values['BLEU-4']:.2f} ROUGE-L={values['ROUGE-L']:.2f}"
            )
        return

    if args.limit:
        log(
            f"WARNING: limited run ({len(final)} captions); "
            "skipping the 100-key submission validation"
        )
    else:
        _validate_submission(final, args.allow_any_keys)
    out_path = Path(args.out) if args.out else ROOT / "submission.json"
    _save_json(out_path, final)

    meta_path = args.output_dir_path / "submission_meta.json"
    _save_json(
        meta_path,
        {
            "meta": meta,
            "pool": {
                "mean_candidates": float(
                    np.mean([len(pool) for pool in pools.values()])
                ),
                "mean_pseudo_refs": float(
                    np.mean([len(refs) for refs in pseudo_refs.values()])
                ),
            },
            "samples": {key: final[key] for key in list(sorted(final))[:5]},
        },
    )
    log(f"saved submission -> {out_path} ({len(final)} captions)")
    for key in list(sorted(final))[:5]:
        print(f"  {key}: {final[key]}")


# --------------------------------------------------------------------------- #
# stage: check
# --------------------------------------------------------------------------- #
def run_check(args: argparse.Namespace) -> None:
    print(f"project root : {ROOT}")
    print(f"data dir     : {args.data_dir_path.resolve()}")
    train_root = resolve_dataset(args.data_dir_path, TRAIN_DIRNAME)
    test_root = resolve_dataset(args.data_dir_path, TEST_DIRNAME)
    train_ds = CaptionDataset(train_root, kind="train")
    test_ds = CaptionDataset(test_root, kind="test")
    print(f"train        : {train_root} | {len(train_ds)} images")
    print(f"test         : {test_root} | {len(test_ds)} images")
    print(f"sample train : {train_ds.keys()[:3]}")
    print(f"sample test  : {test_ds.keys()[:3]}")
    print(f"sample caps  : {train_ds.captions(train_ds.keys()[0])[:2]}")
    print(f"output dir   : {args.output_dir_path.resolve()}")
    print("data layout OK")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["check", "index", "captions", "rerank", "all"],
        default="all",
    )
    parser.add_argument("--mode", choices=["test", "val"], default="test")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--device", default="auto", help="auto | cuda | cpu")
    parser.add_argument(
        "--backend", choices=["remoteclip", "clip"], default="remoteclip"
    )
    parser.add_argument("--arch", default="ViT-B-32")
    parser.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    parser.add_argument("--model-id", default="Salesforce/blip-image-captioning-base")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--per-neighbor", type=int, default=2)
    parser.add_argument("--num-beams", type=int, default=3)
    parser.add_argument("--num-samples", type=int, default=4)
    parser.add_argument("--num-crops", type=int, default=0,
                        help="multi-view: add N corner crops (0=full image only, 4=full+4)")
    parser.add_argument("--crop-scale", type=float, default=0.75,
                        help="size of each crop relative to the image (0-1)")
    parser.add_argument("--max-new-tokens", type=int, default=35)
    parser.add_argument("--min-length", type=int, default=5)
    parser.add_argument("--prompt", default="")
    parser.add_argument(
        "--metric", choices=["cider", "bleu", "rouge"], default="cider"
    )
    parser.add_argument("--length-penalty", type=float, default=0.0)
    parser.add_argument("--clip-weight", type=float, default=0.0,
                        help="blend MBR with CLIPScore(image,candidate); 0=MBR only")
    parser.add_argument("--val-frac", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit", type=int, default=0, help="0 = all images")
    parser.add_argument("--checkpoint-every", type=int, default=20)
    parser.add_argument("--force-index", action="store_true")
    parser.add_argument("--force-captions", action="store_true")
    parser.add_argument(
        "--offline",
        action="store_true",
        help="use only cached Hugging Face weights (never download)",
    )
    parser.add_argument("--out", default=None)
    parser.add_argument("--allow-any-keys", action="store_true")
    parser.add_argument("--external-captions", default=None,
                        help="JSON of extra candidates (submission-style or cache-style) fused into the MBR pool")
    args = parser.parse_args()
    args.data_dir_path = Path(args.data_dir)
    args.output_dir_path = Path(args.output_dir)
    return args


def main() -> None:
    args = parse_args()
    if args.offline:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        log("offline mode: Hugging Face downloads are disabled")

    if args.stage == "check":
        run_check(args)
        return

    args.device = resolve_device(args.device)
    args.output_dir_path.mkdir(parents=True, exist_ok=True)
    (args.output_dir_path / "cache").mkdir(parents=True, exist_ok=True)
    log(
        f"stage={args.stage} mode={args.mode} device={args.device} "
        f"backend={args.backend}"
    )

    if args.stage in {"index", "all"}:
        run_index(args)
    if args.stage in {"captions", "all"}:
        run_captions(args)
    if args.stage in {"rerank", "all"}:
        run_rerank(args)


if __name__ == "__main__":
    main()

"""Image encoders used to build the retrieval gallery.

Two backends:

* ``remoteclip`` (preferred): RemoteCLIP ViT-B-32, a CLIP model fine-tuned for
  remote sensing. Loaded through ``open_clip`` from the Hugging Face repo
  ``chendelong/RemoteCLIP`` (file ``RemoteCLIP-ViT-B-32.pt``).
* ``clip`` (fallback): any HF CLIP model, e.g. ``openai/clip-vit-base-patch32``.

Both expose the same interface::

    enc = get_encoder("remoteclip")
    keys, vectors = encode_dataset(dataset, enc, batch_size=32)

Install the RemoteCLIP backend with::

    pip install open_clip_torch
"""

from __future__ import annotations

import contextlib
from pathlib import Path
from typing import Protocol, Sequence

import numpy as np
import torch
from PIL import Image


def _torch_load(path: str | Path):
    """Load a checkpoint on CPU, compatible with torch >= 2.6 defaults."""
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # older torch versions do not expose ``weights_only``
        return torch.load(path, map_location="cpu")


def _unwrap_state_dict(obj):
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            value = obj.get(key)
            if isinstance(value, dict) and value and all(isinstance(k, str) for k in value):
                return value
    return obj

REMOTECLIP_REPO = "chendelong/RemoteCLIP"
REMOTECLIP_FILES = {
    "ViT-B-32": "RemoteCLIP-ViT-B-32.pt",
    "ViT-L-14": "RemoteCLIP-ViT-L-14.pt",
    "RN50": "RemoteCLIP-RN50.pt",
}


class ImageEncoder(Protocol):
    name: str

    def encode(self, images: Sequence[Image.Image]) -> np.ndarray: ...

    def encode_texts(self, texts: Sequence[str]) -> np.ndarray: ...


class RemoteClipEncoder:
    """RemoteCLIP via open_clip."""

    def __init__(
        self,
        arch: str = "ViT-B-32",
        ckpt_path: str | Path | None = None,
        device: str | torch.device = "cpu",
        batch_size: int = 32,
    ) -> None:
        try:
            import open_clip
        except ImportError as exc:  # pragma: no cover - depends on env
            raise ImportError(
                "RemoteCLIP needs open_clip: pip install open_clip_torch"
            ) from exc

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.name = f"remoteclip-{arch}"

        if ckpt_path is None:
            from huggingface_hub import hf_hub_download

            ckpt_path = hf_hub_download(REMOTECLIP_REPO, REMOTECLIP_FILES[arch])

        model, _, preprocess = open_clip.create_model_and_transforms(arch, pretrained=None)
        state = _unwrap_state_dict(_torch_load(ckpt_path))
        state = {
            (key[len("module."):] if key.startswith("module.") else key): value
            for key, value in state.items()
        }

        target_keys = set(model.state_dict().keys())
        if set(state.keys()) != target_keys:
            # Some export scripts keep a ``model.`` prefix around open_clip keys.
            alt = {
                key[len("model."):]: value
                for key, value in state.items()
                if key.startswith("model.")
            }
            if set(alt.keys()) == target_keys:
                state = alt

        missing, unexpected = model.load_state_dict(state, strict=False)
        if len(missing) > 0.1 * len(target_keys) or len(unexpected) > 0.1 * len(target_keys):
            raise RuntimeError(
                "RemoteCLIP checkpoint is incompatible with "
                f"open_clip arch {arch!r}: {len(missing)} missing / "
                f"{len(unexpected)} unexpected keys"
            )
        if missing or unexpected:
            print(
                f"[RemoteCLIP] loaded with {len(missing)} missing and "
                f"{len(unexpected)} unexpected keys"
            )

        self.model = model.to(self.device).eval()
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(arch)

    @torch.no_grad()
    def encode(self, images: Sequence[Image.Image]) -> np.ndarray:
        chunks: list[np.ndarray] = []
        autocast = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        for start in range(0, len(images), self.batch_size):
            batch = images[start : start + self.batch_size]
            tensor = torch.stack([self.preprocess(img) for img in batch]).to(self.device)
            with autocast:
                feats = self.model.encode_image(tensor)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.float().cpu().numpy())
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), np.float32)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), np.float32)
        chunks: list[np.ndarray] = []
        autocast = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            tokens = self.tokenizer(batch).to(self.device)
            with autocast:
                feats = self.model.encode_text(tokens)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.float().cpu().numpy())
        return np.concatenate(chunks, axis=0)


class HFClipEncoder:
    """Any Hugging Face CLIP model (fallback backend)."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: str | torch.device = "cpu",
        batch_size: int = 32,
    ) -> None:
        from transformers import CLIPModel, CLIPProcessor

        self.device = torch.device(device)
        self.batch_size = batch_size
        self.name = model_id
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.tokenizer = None

    @torch.no_grad()
    def encode(self, images: Sequence[Image.Image]) -> np.ndarray:
        chunks: list[np.ndarray] = []
        autocast = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        for start in range(0, len(images), self.batch_size):
            batch = list(images[start : start + self.batch_size])
            inputs = self.processor(images=batch, return_tensors="pt").to(self.device)
            with autocast:
                feats = self.model.get_image_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.float().cpu().numpy())
        return np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 512), np.float32)

    @torch.no_grad()
    def encode_texts(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 512), np.float32)
        chunks: list[np.ndarray] = []
        autocast = (
            torch.autocast("cuda", dtype=torch.float16)
            if self.device.type == "cuda"
            else contextlib.nullcontext()
        )
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            inputs = self.processor(text=batch, return_tensors="pt", padding=True, truncation=True).to(self.device)
            with autocast:
                feats = self.model.get_text_features(**inputs)
            feats = feats / feats.norm(dim=-1, keepdim=True)
            chunks.append(feats.float().cpu().numpy())
        return np.concatenate(chunks, axis=0)


def get_encoder(backend: str = "remoteclip", device: str = "cpu", **kwargs) -> ImageEncoder:
    if backend == "remoteclip":
        return RemoteClipEncoder(device=device, **kwargs)
    if backend == "clip":
        return HFClipEncoder(device=device, **kwargs)
    raise ValueError(f"unknown backend: {backend!r} (use 'remoteclip' or 'clip')")


def encode_dataset(
    dataset,
    encoder: ImageEncoder,
    batch_size: int = 32,
    progress: bool = True,
) -> tuple[list[str], np.ndarray]:
    """Encode every image of a :class:`CaptionDataset`."""
    keys = dataset.keys()
    chunks: list[np.ndarray] = []
    iterator = range(0, len(keys), batch_size)
    if progress:
        from tqdm import tqdm

        iterator = tqdm(iterator, desc=f"encoding[{encoder.name}]", unit="batch")
    for start in iterator:
        batch_keys = keys[start : start + batch_size]
        images = [dataset.image(k) for k in batch_keys]
        chunks.append(encoder.encode(images))
    vectors = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 1), np.float32)
    return keys, vectors

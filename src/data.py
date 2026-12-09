"""Robust data loading for Track 3 (works with .zip archives OR extracted folders).

The starter notebook hard-codes ``train_nwpu.zip`` / ``test_nwpu_images.zip``.
In this project the data is already extracted, so every consumer should go
through :class:`CaptionDataset` instead of touching ``zipfile`` directly.
"""

from __future__ import annotations

import json
import random
import zipfile
from pathlib import Path
from typing import Iterator

from PIL import Image


class CaptionDataset:
    """Read NWPU images and captions from a folder or a zip archive.

    Parameters
    ----------
    root:
        Either an extracted folder (``train_nwpu/`` containing ``images/`` and
        ``train_captions.json``, or ``test_nwpu_images/``), or a ``.zip`` file.
    kind:
        ``"train"`` (images + 5 captions) or ``"test"`` (images only).
    """

    def __init__(self, root: str | Path, kind: str = "train") -> None:
        if kind not in {"train", "test"}:
            raise ValueError("kind must be 'train' or 'test'")
        self.root = Path(root)
        self.kind = kind
        self._zip: zipfile.ZipFile | None = None
        self._captions: dict[str, list[str]] = {}
        self._image_members: dict[str, str] = {}

        if not self.root.exists():
            raise FileNotFoundError(f"dataset not found: {self.root}")

        if self.root.is_dir():
            self._init_from_dir()
        elif self.root.suffix.lower() == ".zip":
            self._init_from_zip()
        else:
            raise ValueError(f"unsupported dataset path: {self.root}")

    # ------------------------------------------------------------------ #
    # initialisation helpers
    # ------------------------------------------------------------------ #
    def _init_from_dir(self) -> None:
        candidates = [
            self.root / "images",
            self.root,
        ]
        image_dir = next((c for c in candidates if c.is_dir()), None)
        if image_dir is None:
            raise FileNotFoundError(f"no images/ directory under {self.root}")

        files = sorted(p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
        self._image_members = {p.name: str(p) for p in files}

        caps_file = self.root / "train_captions.json"
        if self.kind == "train":
            if not caps_file.exists():
                raise FileNotFoundError(f"missing captions file: {caps_file}")
            self._captions = json.loads(caps_file.read_text(encoding="utf-8"))

    def _init_from_zip(self) -> None:
        self._zip = zipfile.ZipFile(self.root, "r")
        names = self._zip.namelist()
        images = [n for n in names if n.lower().endswith((".jpg", ".jpeg", ".png"))]
        for n in images:
            self._image_members[Path(n).name] = n

        caps_members = [n for n in names if n.endswith("train_captions.json")]
        if self.kind == "train":
            if not caps_members:
                raise FileNotFoundError(f"no train_captions.json inside {self.root}")
            self._captions = json.loads(self._zip.read(caps_members[0]).decode("utf-8"))

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def keys(self) -> list[str]:
        """Sorted image filenames, e.g. ``['001.jpg', ..., '100.jpg']``."""
        return sorted(self._image_members)

    def image(self, key: str) -> Image.Image:
        """Open an image as RGB."""
        if key not in self._image_members:
            raise KeyError(key)
        if self._zip is not None:
            with self._zip.open(self._image_members[key]) as fh:
                return Image.open(fh).convert("RGB")
        return Image.open(self._image_members[key]).convert("RGB")

    def captions(self, key: str) -> list[str]:
        if self.kind != "train":
            raise RuntimeError("captions are only available for kind='train'")
        return self._captions[key]

    def all_captions(self) -> dict[str, list[str]]:
        return dict(self._captions)

    def __len__(self) -> int:
        return len(self._image_members)

    def __iter__(self) -> Iterator[tuple[str, Image.Image]]:
        for key in self.keys():
            yield key, self.image(key)

    def close(self) -> None:
        if self._zip is not None:
            self._zip.close()


def train_val_split(
    keys: list[str],
    val_frac: float = 0.1,
    seed: int = 42,
) -> tuple[list[str], list[str]]:
    """Split at the *image* level (no caption leakage) into train/val."""
    if not 0.0 < val_frac < 1.0:
        raise ValueError("val_frac must be in (0, 1)")
    shuffled = list(keys)
    random.Random(seed).shuffle(shuffled)
    n_val = max(1, int(round(len(shuffled) * val_frac)))
    val = sorted(shuffled[:n_val])
    train = sorted(shuffled[n_val:])
    return train, val

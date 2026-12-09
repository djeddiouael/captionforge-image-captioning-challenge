# Dataset

## NWPU-Captions (Track 3)

The challenge uses a subset of **NWPU-Captions**, a remote-sensing image captioning benchmark derived from NWPU-RESISC45 aerial/satellite scenes. Each image has **five** English reference captions.

| Split | Images | Captions | Resolution |
|---|---|---|---|
| Train | 4,500 | 22,500 (5 per image) | 224 × 224 RGB |
| Test | 100 | hidden | 224 × 224 RGB |

Train image ids range up to `NWPU_31437`, confirming the source corpus (45 scene classes × 700 images at full scale).

## Vocabulary characteristics

The references are highly stereotyped. Frequent content words include:

```
green · trees · buildings · residential · grass · cars · road · sea · river
parking · runways · farmland · airport · harbor · stadium · tennis court
```

Average caption length is **12.3 words** (min 6, max 47). Captions are PTB-tokenised, with punctuation detached (`"farmland ."`).

This distribution is the main reason a retrieval + reranking approach is competitive: injecting dataset-style captions and optimising CIDEr-D directly exploits the vocabulary overlap.

## Expected local layout

The data is **not redistributed** in this repository. Place the official files as follows:

```
train_nwpu/
├── images/
│   ├── NWPU_1.jpg
│   ├── ...
│   └── NWPU_31437.jpg
└── train_captions.json      # { "NWPU_xxxx.jpg": ["cap1", ..., "cap5"], ... }

test_nwpu_images/
├── 001.jpg
├── ...
└── 100.jpg
```

`src/data.py` also accepts the original archives:

- `train_nwpu.zip` (containing `images/` + `train_captions.json`)
- `test_nwpu_images.zip` (flat, `001.jpg … 100.jpg`)

## Obtaining the data

The dataset is distributed through the official challenge channels (course platform / organisers). It is intentionally excluded from this public repository; see [`PUBLICATION.md`](PUBLICATION.md).

## Licensing

NWPU-Captions is a third-party research dataset. Its licence and terms of use are defined by its authors and the challenge organisers. Do not redistribute it without permission.

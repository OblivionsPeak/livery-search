"""Encode local liveries with OpenCLIP and build the searchable index.

Two things happen in one pass over each TGA, because decoding a 2048x2048 TGA is by
far the most expensive step and we only want to pay it once:

1. a CLIP image embedding (what search runs against), and
2. a WebP thumbnail (browsers cannot display TGA at all).

The index is incremental. Liveries already encoded at the same mtime are skipped, so
re-running after downloading a few new paints takes seconds rather than minutes.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .scan import scan, DEFAULT_PAINT_DIR

# ViT-L-14 has noticeably better text->image alignment than B-32, which matters a lot
# for loose style queries like "matte black with no sponsors". ~1.7GB on first run.
MODEL_NAME = "ViT-L-14"
PRETRAINED = "laion2b_s32b_b82k"

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
THUMB_DIR = DATA_DIR / "thumbs"
EMBED_PATH = DATA_DIR / "embeddings.npy"
META_PATH = DATA_DIR / "index.json"

THUMB_SIZE = 512
THUMB_QUALITY = 82
BATCH_SIZE = 16


def _device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model():
    """Load OpenCLIP. Returns (model, preprocess, tokenizer, device)."""
    import open_clip

    device = _device()
    model, _, preprocess = open_clip.create_model_and_transforms(
        MODEL_NAME, pretrained=PRETRAINED, device=device
    )
    model.eval()
    tokenizer = open_clip.get_tokenizer(MODEL_NAME)
    return model, preprocess, tokenizer, device


def _thumb_path(livery_id: str) -> Path:
    # Livery ids contain "/" (car_dir/kind_owner); flatten for a filesystem-safe name.
    return THUMB_DIR / (livery_id.replace("/", "__") + ".webp")


def _write_thumb(image: Image.Image, livery_id: str) -> None:
    thumb = image.copy()
    thumb.thumbnail((THUMB_SIZE, THUMB_SIZE), Image.LANCZOS)
    if thumb.mode not in ("RGB", "RGBA"):
        thumb = thumb.convert("RGB")
    thumb.save(_thumb_path(livery_id), "WEBP", quality=THUMB_QUALITY, method=4)


def _dominant_colors(image: Image.Image, count: int = 5) -> list[str]:
    """Cheap palette extraction: quantize a small copy, return hex, most-used first.

    Fully transparent pixels are dropped first — most of a livery template is empty
    space, and without this every palette comes back as the same washed-out grey.
    """
    small = image.copy()
    small.thumbnail((128, 128), Image.NEAREST)
    if small.mode == "RGBA":
        background = Image.new("RGBA", small.size, (0, 0, 0, 0))
        composited = Image.alpha_composite(background, small)
        pixels = [px[:3] for px in composited.getdata() if px[3] > 32]
        if not pixels:
            return []
        small = Image.new("RGB", (len(pixels), 1))
        small.putdata(pixels)
    else:
        small = small.convert("RGB")

    quantized = small.quantize(colors=count, method=Image.MEDIANCUT)
    palette = quantized.getpalette() or []
    counts = sorted(quantized.getcolors() or [], reverse=True)
    out = []
    for _, idx in counts[:count]:
        r, g, b = palette[idx * 3 : idx * 3 + 3]
        out.append(f"#{r:02x}{g:02x}{b:02x}")
    return out


def build(paint_dir=DEFAULT_PAINT_DIR, force: bool = False) -> dict:
    """Scan, encode, and write the index. Returns a summary dict."""
    THUMB_DIR.mkdir(parents=True, exist_ok=True)

    liveries = scan(paint_dir)
    print(f"found {len(liveries)} liveries")

    previous: dict[str, dict] = {}
    previous_vectors: dict[str, np.ndarray] = {}
    if not force and META_PATH.exists() and EMBED_PATH.exists():
        old_meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        old_vectors = np.load(EMBED_PATH)
        for row, item in enumerate(old_meta.get("liveries", [])):
            if row < len(old_vectors):
                previous[item["id"]] = item
                previous_vectors[item["id"]] = old_vectors[row]
        print(f"reusing {len(previous)} cached embeddings")

    todo = [
        item
        for item in liveries
        if force
        or item.id not in previous
        or previous[item.id].get("mtime") != item.mtime
    ]
    print(f"encoding {len(todo)} new/changed liveries")

    model = preprocess = tokenizer = None
    device = _device()
    if todo:
        print(f"loading {MODEL_NAME} on {device} (first run downloads weights)...")
        model, preprocess, tokenizer, device = load_model()

    vectors: dict[str, np.ndarray] = dict(previous_vectors)
    extras: dict[str, dict] = {}
    failed: list[str] = []

    start = time.time()
    for offset in range(0, len(todo), BATCH_SIZE):
        chunk = todo[offset : offset + BATCH_SIZE]
        tensors, ids = [], []

        for item in chunk:
            try:
                with Image.open(item.path) as raw:
                    raw.load()
                    _write_thumb(raw, item.id)
                    extras[item.id] = {"colors": _dominant_colors(raw)}
                    rgb = raw.convert("RGB")
                tensors.append(preprocess(rgb))
                ids.append(item.id)
            except Exception as exc:  # keep going; one bad TGA must not kill the run
                failed.append(f"{item.id}: {type(exc).__name__} {exc}")

        if not tensors:
            continue

        batch = torch.stack(tensors).to(device)
        with torch.no_grad():
            if device == "cuda":
                with torch.autocast("cuda", dtype=torch.float16):
                    features = model.encode_image(batch)
            else:
                features = model.encode_image(batch)
            features = features.float()
            features /= features.norm(dim=-1, keepdim=True)

        for row, livery_id in enumerate(ids):
            vectors[livery_id] = features[row].cpu().numpy()

        done = min(offset + BATCH_SIZE, len(todo))
        rate = done / max(time.time() - start, 1e-6)
        print(f"  {done}/{len(todo)}  ({rate:.1f}/s)", end="\r", flush=True)

    if todo:
        print()

    # Keep meta rows and embedding rows in the same order — search relies on it.
    kept = [item for item in liveries if item.id in vectors]
    matrix = np.stack([vectors[item.id] for item in kept]).astype(np.float32)

    records = []
    for item in kept:
        record = item.to_dict()
        record["thumb"] = _thumb_path(item.id).name
        cached = extras.get(item.id) or previous.get(item.id, {})
        record["colors"] = cached.get("colors", [])
        records.append(record)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.save(EMBED_PATH, matrix)
    META_PATH.write_text(
        json.dumps(
            {
                "model": MODEL_NAME,
                "pretrained": PRETRAINED,
                "built_at": time.time(),
                "count": len(records),
                "liveries": records,
            },
            indent=1,
        ),
        encoding="utf-8",
    )

    if failed:
        print(f"\n{len(failed)} failed:")
        for line in failed[:10]:
            print("  ", line)

    print(f"\nindexed {len(records)} liveries -> {EMBED_PATH.name} {matrix.shape}")
    return {"count": len(records), "failed": failed, "dims": matrix.shape}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Build the livery search index")
    parser.add_argument("--paint-dir", default=str(DEFAULT_PAINT_DIR))
    parser.add_argument("--force", action="store_true", help="re-encode everything")
    args = parser.parse_args()
    build(args.paint_dir, force=args.force)

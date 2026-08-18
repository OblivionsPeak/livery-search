"""Curate a clean training set out of the indexed liveries.

Built for the base-livery generator: we want paints that are colour, shape and finish
with as little sponsor clutter as possible. Training a model on logo-heavy liveries
teaches it to emit logo-shaped smears, which is exactly the failure we are designing
out by keeping decals in Clearcoat.

Two signals, because neither is trustworthy alone:

* **CLIP** understands "clean, no sponsor logos" semantically but scores it weakly —
  absence-of-a-thing is not what CLIP is good at. Useful as a *relative* ranking.
* **Edge density** is dumb but reliable in the other direction. Text and logos are
  high-frequency detail; base coats, fades and broad stripes are not. A Sobel
  magnitude threshold separates them well.

Ranking on both, normalised within the car, beats either on its own.

    python -m liverysearch.curate porsche992rgt3 --top 60 --out ../livery-forge/data/train
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .embed import THUMB_DIR
from .index import get_index

CLEAN_PROMPT = "a clean simple car livery, solid colours and smooth shapes, no sponsor logos, no text, no decals"
BUSY_PROMPT = "a busy cluttered car livery covered in sponsor logos, text, numbers and decals"


def edge_density(path: Path, size: int = 512) -> float:
    """Fraction of pixels sitting on a strong edge. High => logos/text/fine detail."""
    with Image.open(path) as raw:
        grey = raw.convert("L").resize((size, size), Image.BILINEAR)
    pixels = np.asarray(grey, dtype=np.float32) / 255.0

    # Sobel, written out rather than pulled from scipy to keep dependencies at zero.
    gx = np.zeros_like(pixels)
    gy = np.zeros_like(pixels)
    gx[:, 1:-1] = pixels[:, 2:] - pixels[:, :-2]
    gy[1:-1, :] = pixels[2:, :] - pixels[:-2, :]
    magnitude = np.sqrt(gx * gx + gy * gy)
    return float((magnitude > 0.18).mean())


def _normalise(values: np.ndarray) -> np.ndarray:
    """Scale to 0..1 within this set; flat inputs collapse to 0.5 rather than NaN."""
    low, high = float(values.min()), float(values.max())
    if high - low < 1e-9:
        return np.full_like(values, 0.5)
    return (values - low) / (high - low)


def curate(car_dir: str, top: int = 60, out: Path | str | None = None) -> list[dict]:
    index = get_index()
    rows = [item for item in index.liveries if item["car_dir"] == car_dir]
    if not rows:
        raise SystemExit(f"no indexed liveries for car_dir={car_dir!r}")
    print(f"{len(rows)} liveries for {rows[0]['car_name']}")

    lookup = {item["id"]: row for row, item in enumerate(index.liveries)}
    vectors = np.stack([index.vectors[lookup[item["id"]]] for item in rows])

    # Contrastive: how much more "clean" than "busy" does CLIP think each one is.
    clean_vec = index.encode_text(CLEAN_PROMPT)
    busy_vec = index.encode_text(BUSY_PROMPT)
    clip_score = vectors @ clean_vec - vectors @ busy_vec

    print("measuring edge density...")
    edges = np.array([edge_density(THUMB_DIR / item["thumb"]) for item in rows])

    # Low edge density is good, so invert it before combining.
    combined = 0.5 * _normalise(clip_score) + 0.5 * (1.0 - _normalise(edges))

    ranked = []
    for position, item in enumerate(rows):
        ranked.append(
            {
                **item,
                "clip_clean": round(float(clip_score[position]), 4),
                "edge_density": round(float(edges[position]), 4),
                "clean_score": round(float(combined[position]), 4),
            }
        )
    ranked.sort(key=lambda entry: -entry["clean_score"])

    print(f"\ncleanest {min(10, len(ranked))}:")
    for entry in ranked[:10]:
        print(f"  {entry['clean_score']:.3f}  edges={entry['edge_density']:.3f}  "
              f"clip={entry['clip_clean']:+.3f}  {' '.join(entry['colors'][:3])}")
    print("busiest 5:")
    for entry in ranked[-5:]:
        print(f"  {entry['clean_score']:.3f}  edges={entry['edge_density']:.3f}  "
              f"clip={entry['clip_clean']:+.3f}  {' '.join(entry['colors'][:3])}")

    if out:
        out_dir = Path(out)
        out_dir.mkdir(parents=True, exist_ok=True)
        for existing in out_dir.glob("*.png"):
            existing.unlink()
        kept = ranked[:top]
        for rank, entry in enumerate(kept):
            # Full-resolution source, not the thumbnail — training wants real pixels.
            with Image.open(entry["path"]) as raw:
                raw.convert("RGB").save(out_dir / f"{rank:03d}_{entry['owner_id']}.png")
        print(f"\nwrote {len(kept)} training images -> {out_dir}")

    return ranked


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Curate a clean livery training set")
    parser.add_argument("car_dir", help="e.g. porsche992rgt3")
    parser.add_argument("--top", type=int, default=60)
    parser.add_argument("--out", default=None, help="write the top N as PNGs here")
    args = parser.parse_args()
    curate(args.car_dir, args.top, args.out)

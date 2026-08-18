"""Load the built index and answer queries against it.

Everything is cosine similarity over L2-normalised CLIP vectors, so a dot product is
all that is needed. At a few thousand liveries a plain numpy matmul is far faster than
the round trip to any vector database would be.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np

from .embed import EMBED_PATH, META_PATH, THUMB_DIR, load_model

# Prompt scaffolding. CLIP responds better to a descriptive sentence than a bare
# phrase, and these textures are UV templates rather than photos of cars — saying so
# measurably improves ranking.
PROMPT_TEMPLATE = "a car livery texture, {}"

# Query sugar: let people type natural things that CLIP alone reads poorly.
QUERY_EXPANSIONS = {
    r"\bno sponsors?\b": "clean unbranded plain with no sponsor logos or decals",
    r"\bplain\b": "plain solid single colour minimal design",
    r"\bgulf\b": "Gulf Oil racing livery, powder blue with a wide orange stripe",
    r"\bmartini\b": "Martini Racing livery, white with red and dark blue stripes",
    r"\brothmans?\b": "Rothmans livery, white with blue and red stripes",
    r"\bmatte\b": "matte flat non-reflective finish",
    r"\bchrome\b": "chrome mirror metallic reflective finish",
    r"\bcamo\b": "camouflage pattern",
    r"\bretro\b": "retro vintage 1970s classic racing design",
}


class LiveryIndex:
    def __init__(self, meta: dict, vectors: np.ndarray):
        self.meta = meta
        self.liveries: list[dict] = meta["liveries"]
        self.vectors = vectors
        self._by_id = {item["id"]: row for row, item in enumerate(self.liveries)}
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._device = None

    # -- loading -----------------------------------------------------------

    @classmethod
    def load(cls) -> "LiveryIndex":
        if not META_PATH.exists() or not EMBED_PATH.exists():
            raise FileNotFoundError(
                "No index found. Build one first:  python -m liverysearch.embed"
            )
        meta = json.loads(META_PATH.read_text(encoding="utf-8"))
        vectors = np.load(EMBED_PATH)
        if len(meta["liveries"]) != len(vectors):
            raise ValueError(
                f"index corrupt: {len(meta['liveries'])} records vs {len(vectors)} vectors"
            )
        return cls(meta, vectors)

    def _ensure_model(self):
        """CLIP is only needed for text queries, so load it lazily."""
        if self._model is None:
            self._model, self._preprocess, self._tokenizer, self._device = load_model()
        return self._model, self._tokenizer, self._device

    def clip_parts(self):
        """(model, preprocess, device) for callers that need to encode images too.

        Shares this index's already-loaded weights — the generator would otherwise
        load a second copy of ViT-L-14 onto the GPU just to get the transform.
        """
        self._ensure_model()
        return self._model, self._preprocess, self._device

    # -- querying ----------------------------------------------------------

    @staticmethod
    def expand(query: str) -> str:
        text = query.strip()
        for pattern, replacement in QUERY_EXPANSIONS.items():
            text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
        return PROMPT_TEMPLATE.format(text)

    def encode_text(self, query: str) -> np.ndarray:
        import torch

        model, tokenizer, device = self._ensure_model()
        tokens = tokenizer([self.expand(query)]).to(device)
        with torch.no_grad():
            features = model.encode_text(tokens).float()
            features /= features.norm(dim=-1, keepdim=True)
        return features[0].cpu().numpy()

    def _filtered_rows(self, car=None, car_class=None, kind=None) -> np.ndarray:
        mask = np.ones(len(self.liveries), dtype=bool)
        for row, item in enumerate(self.liveries):
            if car and item["car_dir"] != car:
                mask[row] = False
            elif car_class and item["car_class"] != car_class:
                mask[row] = False
            elif kind and item["kind"] != kind:
                mask[row] = False
        return np.flatnonzero(mask)

    def _rank(self, query_vector, rows, limit):
        scores = self.vectors[rows] @ query_vector
        # argpartition beats a full sort once the corpus grows past a few thousand.
        top = np.argpartition(-scores, min(limit, len(scores) - 1))[:limit]
        top = top[np.argsort(-scores[top])]
        results = []
        for position in top:
            item = dict(self.liveries[rows[position]])
            item["score"] = round(float(scores[position]), 4)
            results.append(item)
        return results

    def search(self, query: str, limit=60, **filters) -> list[dict]:
        rows = self._filtered_rows(**filters)
        if len(rows) == 0:
            return []
        return self._rank(self.encode_text(query), rows, min(limit, len(rows)))

    def similar(self, livery_id: str, limit=60, **filters) -> list[dict]:
        if livery_id not in self._by_id:
            raise KeyError(livery_id)
        source = self.vectors[self._by_id[livery_id]]
        rows = self._filtered_rows(**filters)
        rows = rows[rows != self._by_id[livery_id]]  # never return the query itself
        if len(rows) == 0:
            return []
        return self._rank(source, rows, min(limit, len(rows)))

    def browse(self, limit=60, **filters) -> list[dict]:
        rows = self._filtered_rows(**filters)
        return [dict(self.liveries[row]) for row in rows[:limit]]

    def duplicates(self, threshold=0.97) -> list[list[dict]]:
        """Cluster near-identical liveries — the same paint downloaded under several ids."""
        similarity = self.vectors @ self.vectors.T
        np.fill_diagonal(similarity, 0)
        seen, clusters = set(), []
        for row in range(len(self.liveries)):
            if row in seen:
                continue
            members = np.flatnonzero(similarity[row] >= threshold)
            members = [m for m in members if m not in seen]
            if not members:
                continue
            group = [row] + members
            seen.update(group)
            clusters.append([dict(self.liveries[m]) for m in group])
        return sorted(clusters, key=len, reverse=True)

    def facets(self) -> dict:
        cars, classes = {}, {}
        for item in self.liveries:
            cars.setdefault(item["car_dir"], {"name": item["car_name"], "count": 0})
            cars[item["car_dir"]]["count"] += 1
            classes[item["car_class"]] = classes.get(item["car_class"], 0) + 1
        return {
            "cars": sorted(
                ({"dir": k, **v} for k, v in cars.items()),
                key=lambda entry: -entry["count"],
            ),
            "classes": sorted(
                ({"name": k, "count": v} for k, v in classes.items()),
                key=lambda entry: -entry["count"],
            ),
            "total": len(self.liveries),
        }


@lru_cache(maxsize=1)
def get_index() -> LiveryIndex:
    return LiveryIndex.load()

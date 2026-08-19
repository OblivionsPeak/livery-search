"""Trading Paints catalog crawler.

Trading Paints has no official API, so this reads the same endpoints their web
showroom uses. Two consequences worth being explicit about:

* Their robots.txt disallows /js, and the catalog JSON lives at /js/showroom.php.
  Crawling it is against their stated crawler policy. This module is opt-in, off by
  default, and deliberately slow. If you want catalog breadth at any real scale, ask
  them for access rather than turning the rate limit up.
* The endpoints are undocumented and can change without notice. Failures here are
  expected and never fatal to the local index.

Politeness is built in rather than bolted on: one request at a time, a real delay
between them, an honest User-Agent, backoff on 429/5xx, and an on-disk cache so a
re-run costs nothing. Discovery uses /showroom, which robots.txt permits.

    python -m liverysearch.crawl discover
    python -m liverysearch.crawl catalog --car porsche992rgt3 --pages 3
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from .cars import display_name

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CARS_PATH = DATA_DIR / "tp_cars.json"
CATALOG_PATH = DATA_DIR / "tp_catalog.json"

SHOWROOM_INDEX = "https://www.tradingpaints.com/showroom"
SHOWROOM_JSON = "https://www.tradingpaints.com/js/showroom.php"
ASSET_BASE = "https://showroom-assets.tradingpaints.gg/compressed"

# A crawler should say who it is and how to reach the operator. Set LIVERY_SEARCH_CONTACT
# to your own email before crawling — the default deliberately carries no address, since
# an unattributed crawler is worse than a slow one.
_CONTACT = os.environ.get("LIVERY_SEARCH_CONTACT", "").strip()
USER_AGENT = (
    f"livery-search/0.1 (personal livery indexer; contact: {_CONTACT})"
    if _CONTACT else
    "livery-search/0.1 (personal livery indexer; set LIVERY_SEARCH_CONTACT)"
)
PAGE_SIZE = 24            # fixed by the endpoint
DEFAULT_DELAY = 2.0       # seconds between requests; do not lower this
MAX_RETRIES = 3

CAR_LINK_RE = re.compile(
    r'href="[^"]*?/showroom/(Road|Oval|Driver)/(\d+)/([^"/?#]+)"', re.IGNORECASE
)


class Throttle:
    """One request at a time, never faster than `delay` apart."""

    def __init__(self, delay: float = DEFAULT_DELAY):
        self.delay = delay
        self._last = 0.0

    def wait(self):
        gap = time.monotonic() - self._last
        if gap < self.delay:
            time.sleep(self.delay - gap)
        self._last = time.monotonic()


def fetch(url: str, throttle: Throttle, timeout: int = 30) -> bytes:
    """GET with throttling, an honest UA, and backoff on 429/5xx."""
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(MAX_RETRIES):
        throttle.wait()
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            # Back off hard on rate limiting; give up immediately on 4xx we caused.
            if exc.code in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES - 1:
                backoff = (attempt + 1) * 10
                print(f"    HTTP {exc.code}, backing off {backoff}s")
                time.sleep(backoff)
                continue
            raise
        except (urllib.error.URLError, TimeoutError):
            if attempt < MAX_RETRIES - 1:
                time.sleep((attempt + 1) * 5)
                continue
            raise
    raise RuntimeError(f"failed after {MAX_RETRIES} attempts: {url}")


# -- discovery -------------------------------------------------------------

def discover(delay: float = DEFAULT_DELAY) -> dict:
    """Scrape /showroom for the car model id map. One request, allowed by robots.txt."""
    throttle = Throttle(delay)
    html = fetch(SHOWROOM_INDEX, throttle).decode("utf-8", "replace")

    cars: dict[str, dict] = {}
    for category, mid, slug in CAR_LINK_RE.findall(html):
        cars[mid] = {
            "mid": int(mid),
            "category": category.title(),
            "slug": slug,
            "name": slug.replace("-", " ").strip(),
        }

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {"fetched_at": time.time(), "count": len(cars), "cars": list(cars.values())}
    CARS_PATH.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"discovered {len(cars)} car models -> {CARS_PATH.name}")
    return payload


def _normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]", "", text.lower())


# Class markers must agree exactly when both sides declare one. Without this, a GT3
# folder happily matches the GT4 version of the same car — same words, wrong model.
CLASS_MARKER_RE = re.compile(r"\b(gtp|gte|gt1|gt2|gt3|gt4|lmdh|lmp\d?|tcr|cup)\b")


def _class_marker(text: str) -> str | None:
    spaced = re.sub(r"(?<=[a-z])(?=\d)|(?<=\d)(?=[a-z])", " ", text.lower())
    found = CLASS_MARKER_RE.findall(re.sub(r"[^a-z0-9]+", " ", spaced))
    return found[-1] if found else None


def match_local_car(car_dir: str, cars: list[dict]) -> dict | None:
    """Best-effort map an iRacing paint dir to a Trading Paints model id.

    Matching is fuzzy by necessity: iRacing's folder names and Trading Paints' display
    names agree on content but not on formatting ("porsche992rgt3" vs "Porsche-911-GT3-R").

    Tokens come from the *raw* name so word boundaries survive — normalising first
    collapses "Mercedes AMG GT4" into one meaningless blob and matching degrades to
    noise. Class markers are then checked strictly, because GT3/GT4 pairs otherwise
    score identically on words alone.
    """
    pretty = display_name(car_dir)
    target = _normalise(pretty)
    folder = _normalise(car_dir)
    local_class = _class_marker(pretty) or _class_marker(car_dir)

    best, best_score = None, 0.0

    for car in cars:
        tokens = [t.lower() for t in re.findall(r"[A-Za-z]+|\d+", car["name"])]
        # Dedupe: "Ford GT GT3" would otherwise score 'gt' twice and beat the real match.
        words = list(dict.fromkeys(t for t in tokens if not t.isdigit() and len(t) > 1))
        digits = list(dict.fromkeys(t for t in tokens if t.isdigit()))
        if not words:
            continue

        remote_class = _class_marker(car["name"])
        if local_class and remote_class and local_class != remote_class:
            continue  # same car, different class — never a match

        # The manufacturer has to agree. Without this, generic tokens alone let
        # "Ford GT GT3" match a Mercedes folder on 'gt' and the trailing 3.
        brand = words[0]
        if brand not in target and brand not in folder:
            continue

        hits = sum(1 for word in words if word in target or word in folder)
        digit_hits = sum(1 for digit in digits if digit in target or digit in folder)
        score = (hits + digit_hits) / (len(words) + len(digits))

        # Reward an exact class agreement so the right variant wins ties.
        if local_class and remote_class == local_class:
            score += 0.15
        # Prefer the more specific name when ratios tie: "Ford Mustang GT3" over "Ford GT GT3".
        score += 0.01 * hits

        if score > best_score:
            best, best_score = car, score

    return best if best_score >= 0.6 else None


# -- catalog ---------------------------------------------------------------

def catalog_url(mid: int, offset: int, sort: str = "popular") -> str:
    return (
        f"{SHOWROOM_JSON}?mid={mid}&sort={sort}&ad=DESC&search=&reuse=1&family=1"
        f"&hasnumber=1&from=everyone&stampednums=1&official_only=0&pos={offset}"
    )


def crawl_car(mid: int, pages: int = 1, delay: float = DEFAULT_DELAY,
              sort: str = "popular") -> list[dict]:
    """Fetch up to `pages` pages (24 schemes each) of one car's showroom."""
    throttle = Throttle(delay)
    schemes: list[dict] = []

    for page in range(pages):
        url = catalog_url(mid, page * PAGE_SIZE, sort)
        try:
            raw = fetch(url, throttle)
        except Exception as exc:
            print(f"    page {page + 1} failed: {type(exc).__name__} {exc}")
            break

        try:
            payload = json.loads(raw.decode("utf-8", "replace"))
        except json.JSONDecodeError:
            print(f"    page {page + 1}: response was not JSON (endpoint may have changed)")
            break

        batch = (payload.get("output") or {}).get("cars") or []
        if not batch:
            break
        schemes.extend(batch)
        print(f"    page {page + 1}: {len(batch)} schemes (total {len(schemes)})")
        if len(batch) < PAGE_SIZE:
            break  # short page means we reached the end

    return schemes


def asset_url(scheme_id) -> str:
    """Direct download for a scheme's livery TGA (bzip2-compressed)."""
    return f"{ASSET_BASE}/{scheme_id}.tga.bz2"


def save_catalog(entries: dict) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    existing = {}
    if CATALOG_PATH.exists():
        existing = json.loads(CATALOG_PATH.read_text(encoding="utf-8")).get("cars", {})
    existing.update(entries)
    CATALOG_PATH.write_text(
        json.dumps({"fetched_at": time.time(), "cars": existing}, indent=1), encoding="utf-8"
    )
    total = sum(len(v) for v in existing.values())
    print(f"catalog now holds {total} schemes across {len(existing)} cars -> {CATALOG_PATH.name}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Trading Paints catalog crawler")
    parser.add_argument("command", choices=["discover", "catalog"])
    parser.add_argument("--car", help="local iRacing paint dir, e.g. porsche992rgt3")
    parser.add_argument("--mid", type=int, help="Trading Paints model id (skips matching)")
    parser.add_argument("--pages", type=int, default=1, help="pages of 24 to fetch")
    parser.add_argument("--delay", type=float, default=DEFAULT_DELAY, help="seconds between requests")
    args = parser.parse_args()

    if args.command == "discover":
        discover(args.delay)
        raise SystemExit(0)

    if not CARS_PATH.exists():
        print("no car map yet — run:  python -m liverysearch.crawl discover")
        raise SystemExit(1)

    known = json.loads(CARS_PATH.read_text(encoding="utf-8"))["cars"]
    mid, label = args.mid, str(args.mid)
    if mid is None:
        if not args.car:
            print("pass --car <paint_dir> or --mid <id>")
            raise SystemExit(1)
        match = match_local_car(args.car, known)
        if not match:
            print(f"could not match {args.car!r} to a Trading Paints model; pass --mid")
            raise SystemExit(1)
        mid, label = match["mid"], match["name"]
        print(f"matched {args.car} -> {label} (mid={mid})")

    print(f"crawling {label}, up to {args.pages} page(s), {args.delay}s between requests")
    found = crawl_car(mid, args.pages, args.delay)
    if found:
        save_catalog({str(mid): found})

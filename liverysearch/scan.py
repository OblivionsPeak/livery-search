"""Discover livery files in the local iRacing paint folder.

Layout written by the Trading Paints client:

    paint/<car_dir>/car_<customer_id>.tga         <- a car livery   (indexed)
    paint/<car_dir>/car_team_<team_id>.tga        <- a team livery  (indexed)
    paint/<car_dir>/car_spec_<id>.mip|.tga        <- spec map       (skipped)
    paint/<car_dir>/car_spec_team_<id>.mip|.tga   <- team spec map  (skipped)
    paint/<car_dir>/car_num_<id>.tga              <- number layer   (skipped)
    paint/<car_dir>/car_decal_<id>.tga            <- decal layer    (skipped)
    paint/<car_dir>/helmet_<id>.tga               <- helmet         (skipped)
    paint/<car_dir>/suit_<id>.tga                 <- suit           (skipped)

Only full car and team liveries are indexed. Two traps here, both found the hard way:

* Team liveries are `car_team_<id>`, NOT `team_<id>` as the unofficial Trading Paints
  docs suggest — they are the majority of a typical library, so missing them loses
  most of the corpus.
* `car_spec_`, `car_num_` and `car_decal_` all start with `car_`, so a `car_*` glob
  over-counts badly. Matching is anchored on digits-then-extension to exclude them.
"""

import os
from dataclasses import dataclass, asdict
from pathlib import Path
import re

from .cars import display_name, car_class

# Anchored on digits-then-extension so `car_spec_123.tga`, `car_num_123.tga` and
# `car_decal_123.tga` are all excluded, while `car_team_123.tga` is captured.
LIVERY_RE = re.compile(r"^car_(team_)?(\d+)\.tga$", re.IGNORECASE)

DEFAULT_PAINT_DIR = Path(os.path.expanduser("~")) / "Documents" / "iRacing" / "paint"


@dataclass
class Livery:
    id: str            # stable id: "<car_dir>/<kind>_<owner_id>"
    path: str          # absolute path to the .tga
    car_dir: str       # iRacing paint folder name
    car_name: str      # human-readable car name
    car_class: str     # coarse class bucket
    kind: str          # "car" or "team"
    owner_id: str      # iRacing customer id or team id
    bytes: int
    mtime: float
    has_spec: bool     # a matching spec map exists alongside

    def to_dict(self):
        return asdict(self)


def _spec_exists(folder: Path, kind: str, owner_id: str) -> bool:
    """A spec map sits beside the livery as car_spec_<id> / car_spec_team_<id>."""
    stem = f"car_spec_team_{owner_id}" if kind == "team" else f"car_spec_{owner_id}"
    return (folder / f"{stem}.mip").exists() or (folder / f"{stem}.tga").exists()


def scan(paint_dir: Path | str = DEFAULT_PAINT_DIR) -> list[Livery]:
    """Walk the paint folder recursively and return every car/team livery found."""
    paint_dir = Path(paint_dir)
    if not paint_dir.is_dir():
        raise FileNotFoundError(f"iRacing paint folder not found: {paint_dir}")

    found: list[Livery] = []

    # Recursive: some libraries nest liveries deeper than one folder level.
    for entry in paint_dir.rglob("car_*.tga"):
        match = LIVERY_RE.match(entry.name)
        if not match or not entry.is_file():
            continue

        kind = "team" if match.group(1) else "car"
        owner_id = match.group(2)

        folder = entry.parent
        relative = folder.relative_to(paint_dir).as_posix()
        # Loose liveries sitting at the paint root belong to no specific car.
        car_dir = "_root" if relative == "." else relative

        try:
            stat = entry.stat()
        except OSError:
            continue

        found.append(
            Livery(
                id=f"{car_dir}/{kind}_{owner_id}",
                path=str(entry),
                car_dir=car_dir,
                car_name=display_name(car_dir) if car_dir != "_root" else "Unassigned",
                car_class=car_class(car_dir) if car_dir != "_root" else "Other",
                kind=kind,
                owner_id=owner_id,
                bytes=stat.st_size,
                mtime=stat.st_mtime,
                has_spec=_spec_exists(folder, kind, owner_id),
            )
        )

    found.sort(key=lambda item: (item.car_dir, item.kind, item.owner_id))
    return found


if __name__ == "__main__":
    import collections

    liveries = scan()
    print(f"{len(liveries)} liveries across {len({item.car_dir for item in liveries})} cars\n")

    by_car = collections.Counter(item.car_name for item in liveries)
    for name, count in by_car.most_common(15):
        print(f"  {count:4d}  {name}")

    print()
    by_class = collections.Counter(item.car_class for item in liveries)
    for name, count in by_class.most_common():
        print(f"  {count:4d}  {name}")

    kinds = collections.Counter(item.kind for item in liveries)
    specs = sum(1 for item in liveries if item.has_spec)
    print(f"\nkinds: {dict(kinds)} | with spec map: {specs}")

"""Cross-check geometry-derived tile labels against pinned corpus counts.

Needs ``data/``, which not every checkout has, so it is a script, not a test.

Usage: ``uv run coral-verify-tile-labels [--tile-sizes 512]``
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modeling.tile_labels import (
    _resolve_repo_path,
    oocyte_area_fractions_for_manifest,
)

# Pinned 2026-09-04; re-pinned 2026-11-24 for canonical_geometry.
EXPECTED: dict[tuple[int, str], dict[str, int]] = {
    (512, "train"): {"n": 32521, "centroid": 1160, "gt0": 5605, "ge05": 5061,
                     "ge10": 4785, "ge25": 4047, "ge50": 2942},
    (512, "val"): {"n": 7723, "centroid": 369, "gt0": 1389, "ge05": 1263,
                   "ge10": 1190, "ge25": 1006, "ge50": 696},
    (512, "test"): {"n": 3949, "centroid": 124, "gt0": 515, "ge05": 439,
                    "ge10": 394, "ge25": 292, "ge50": 197},
    (1024, "train"): {"n": 8066, "centroid": 908, "gt0": 1896, "ge05": 1633,
                      "ge10": 1487, "ge25": 1108, "ge50": 617},
    (1024, "val"): {"n": 1932, "centroid": 269, "gt0": 491, "ge05": 427,
                    "ge10": 379, "ge25": 276, "ge50": 148},
    (1024, "test"): {"n": 879, "centroid": 101, "gt0": 175, "ge05": 135,
                     "ge10": 113, "ge25": 70, "ge50": 36},
}
THRESHOLDS: tuple[tuple[str, float], ...] = (
    ("gt0", 0.0), ("ge05", 0.05), ("ge10", 0.10), ("ge25", 0.25), ("ge50", 0.50),
)
FIELDS = ("n", "centroid", "gt0", "ge05", "ge10", "ge25", "ge50")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--tiles-dir", default="data/tiles", help="Root of the per-cut tile manifests."
    )
    parser.add_argument(
        "--cuts-dir", default="data/cuts", help="Root of the cut-local annotation GeoJSONs."
    )
    parser.add_argument(
        "--split-manifest", default="data/splits/split_manifest.json",
        help="Slide-to-split manifest.",
    )
    parser.add_argument(
        "--tile-sizes", type=int, nargs="+", default=[512, 1024],
        help="Tile sizes to check. Default: 512 1024.",
    )
    return parser.parse_args(argv)


def _count(args: argparse.Namespace) -> dict[tuple[int, str], collections.Counter]:
    # Anchor paths exactly as tile_labels does.
    tiles_root = _resolve_repo_path(args.tiles_dir)
    cuts_root = _resolve_repo_path(args.cuts_dir)
    split_path = _resolve_repo_path(args.split_manifest)

    split = json.loads(split_path.read_text(encoding="utf-8"))["slides"]
    counts: dict[tuple[int, str], collections.Counter] = collections.defaultdict(
        collections.Counter
    )
    manifests = sorted(glob.glob(str(tiles_root / "*" / "*" / "*_tile_manifest.json")))
    if not manifests:
        raise SystemExit(f"No tile manifests found under {tiles_root}")

    for manifest_path in manifests:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        stem, cut = manifest["stem"], manifest["cut_name"]
        # Reuse the parse; manifests total ~636 MB.
        fractions = oocyte_area_fractions_for_manifest(
            manifest,
            cuts_root / stem / f"{cut}_annotations.geojson",
            tile_sizes=tuple(args.tile_sizes),
            manifest_path=Path(manifest_path),
        )
        if stem not in split:
            raise SystemExit(
                f"{stem} has tiles under {tiles_root} but no entry in {split_path}; "
                "the split manifest and the tile tree disagree."
            )
        assigned = split[stem]["split"]
        for tile in manifest["tiles"]:
            size = tile["tile_size"]
            if size not in args.tile_sizes:
                continue
            counter = counts[(size, assigned)]
            fraction = fractions[tile["tile_id"]]
            counter["n"] += 1
            counter["centroid"] += bool(tile["has_oocyte"])
            for name, threshold in THRESHOLDS:
                hit = fraction > threshold if threshold == 0.0 else fraction >= threshold
                if hit:
                    counter[name] += 1
    return counts


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)

    # Refuse unpinned sizes rather than pass vacuously.
    pinned_sizes = sorted({size for size, _ in EXPECTED})
    unpinned = [size for size in args.tile_sizes if size not in pinned_sizes]
    if unpinned:
        print(
            f"No pinned cells for tile size(s) {unpinned}; pinned sizes are "
            f"{pinned_sizes}. Refusing to report a pass over only the pinned subset."
        )
        return 2

    counts = _count(args)

    checked = mismatched = 0
    for key in sorted(EXPECTED, key=lambda pair: (pair[0], pair[1])):
        if key[0] not in args.tile_sizes:
            continue
        for field in FIELDS:
            checked += 1
            expected, got = EXPECTED[key][field], counts[key][field]
            if expected != got:
                mismatched += 1
                print(
                    f"MISMATCH  {key[0]:>4} px  {key[1]:<5}  {field:<8} "
                    f"expected {expected}, got {got}"
                )

    if not checked:
        # Unreachable; never exit 0 having checked nothing.
        print(f"No pinned cells were checked for tile sizes {args.tile_sizes}.")
        return 2
    if mismatched:
        print(f"\n{mismatched} of {checked} cells differ from the pinned corpus counts.")
        return 1
    print(f"All {checked} pinned cells match.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Write the annotation QC table, its overlaps and a summary for every cut under a root."""

from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modeling.cut_exclusions import DEFAULT_CUT_EXCLUSIONS, load_cut_exclusions
from src.modeling.output_dirs import path_exists, publish_directory
from src.qc.annotation_report import annotation_table, summarise

ANNOTATIONS_CSV = "annotations.csv"
OVERLAPS_CSV = "overlaps.csv"
SUMMARY_JSON = "summary.json"


def main(argv: list[str] | None = None) -> int:
    """Build the report into a new directory; refuses one that already exists."""
    args = _parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    cuts_root, cut_exclusions, out = (_repo_path(path) for path in
                                      (args.cuts_root, args.cut_exclusions, args.out))
    if path_exists(out):
        raise SystemExit(f"{out} already exists; choose another --out")

    exclusions = load_cut_exclusions(cut_exclusions)
    annotations, overlaps = annotation_table(cuts_root, exclusions.excluded)
    summary = summarise(annotations, overlaps) | {
        "inputs": {"cuts_root": str(cuts_root),
                   "cut_exclusions": str(cut_exclusions),
                   "cut_exclusions_sha256": exclusions.sha256},
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": _git_dirty(),
    }
    _write_report(out, annotations, overlaps, summary)
    print(json.dumps({"annotations": summary["annotations"],
                      "unassigned": summary["unassigned"], "flags": summary["flags"]}, indent=2))
    return 0


def _write_report(out: Path, annotations: pd.DataFrame, overlaps: pd.DataFrame,
                  summary: dict) -> None:
    def write(staging: Path) -> None:
        annotations.to_csv(staging / ANNOTATIONS_CSV, index=False)
        overlaps.to_csv(staging / OVERLAPS_CSV, index=False)
        (staging / SUMMARY_JSON).write_text(json.dumps(summary, indent=2) + "\n",
                                            encoding="utf-8")

    publish_directory(out, write, overwrite=False)


def _repo_path(path: str | Path) -> Path:
    return Path(os.path.abspath(REPO_ROOT / path))


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Relative paths are read from the repository root.")
    parser.add_argument("--cuts-root", required=True,
                        help="directory with one subdirectory per slide, e.g. data/cuts")
    parser.add_argument("--out", required=True,
                        help="output directory, e.g. data/qc/annotation_qc/<name>")
    parser.add_argument("--cut-exclusions", default=DEFAULT_CUT_EXCLUSIONS,
                        help="cut exclusion CSV; excluded cuts are reported, not skipped")
    return parser.parse_args(argv)


def _git(*command: str) -> str | None:
    result = subprocess.run(["git", "-C", str(REPO_ROOT), *command],
                            capture_output=True, text=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _git_dirty() -> bool | None:
    status = _git("status", "--porcelain")
    return None if status is None else bool(status)


if __name__ == "__main__":
    raise SystemExit(main())

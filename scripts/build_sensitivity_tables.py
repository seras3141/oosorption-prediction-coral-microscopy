#!/usr/bin/env python3
"""Rebuild the seed noise floors and sensitivity tables from every CV result on disk."""

from __future__ import annotations

import argparse
import functools
import json
import math
import operator
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modeling.cross_validation import DEFAULT_CV_OUTPUT_DIR
from src.modeling.output_dirs import publish_directory
from src.modeling.sensitivity_analysis import analyse, recorded_config
from src.modeling.tile_index import _resolve_repo_path

DEFAULT_OUTPUT_DIR = f"{DEFAULT_CV_OUTPUT_DIR}/sensitivity"
FLOOR_FIELDS = ("seeds", "cv_run_ids", "fold_mean_lifts", "noise", "noise_share_of_mean",
                "auprc_range", "max_per_fold_seed_sd")
ROW_FIELDS = ("parameter", "value", "reference_value", "cv_run_id", "reference_cv_run_id",
              "fold_mean_lift", "reference_fold_mean_lift", "delta", "noise", "ratio", "verdict",
              "fold_auprc_deltas", "best_epochs", "reference_best_epochs",
              "identical_to_reference", "adopted")
LABEL_FIELDS = ("architecture", "encoder_name", "tile_size", "label_rule", "augmentation")
TABLES = ("noise_floors", "sensitivity_rows", "skipped_runs")
NUMBER = (int, float)
OPTIONAL_NUMBER = (*NUMBER, type(None))
CONFIG_FIELDS = {
    "architecture": (str,), "tile_size": (int,), "seed": (int,),
    "lr": NUMBER, "weight_decay": NUMBER, "batch_size": (int,), "patience": (int,),
    "positive_fraction": NUMBER, "min_oocyte_area_fraction": OPTIONAL_NUMBER,
    "hard_negative_mining": (bool,), "warmup_epochs": (int,),
    "hard_negative_pool_fraction": NUMBER, "hard_negative_share": NUMBER,
    "head_hidden_dim": (int,), "head_dropout": NUMBER, "quadrant_pooling": (str,),
    "oosorption_share": OPTIONAL_NUMBER,
}
SUMMARY_FIELDS = {("auprc", "mean"): OPTIONAL_NUMBER, ("auprc_lift", "mean"): OPTIONAL_NUMBER}
FOLD_FIELDS = {"fold": (int,), "auprc": OPTIONAL_NUMBER, "best_epoch": (int, type(None))}


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cv-dir", default=DEFAULT_CV_OUTPUT_DIR,
                        help="Holds one directory per CV run, each with a cv_results.json.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args(argv)


def load_cv_results(cv_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Every cv_results.json one level below ``cv_dir``, and the ones that cannot be used."""
    results, unreadable = [], []
    for path in sorted(cv_dir.glob("*/cv_results.json")):
        name = path.parent.name
        try:
            run = json.loads(path.read_text(encoding="utf-8"))
            run_id = run["cv_run_id"]
            _check_fields_read(run)
        except (OSError, ValueError, KeyError, TypeError, ArithmeticError) as error:
            unreadable.append({"cv_run_id": name, "reason": f"unreadable {path}: {error!r}"})
            continue
        if run_id != name:
            unreadable.append({"cv_run_id": name,
                               "reason": f"directory name differs from cv_run_id {run_id}"})
        else:
            results.append(run)
    return results, unreadable


def _check_fields_read(run: dict[str, Any]) -> None:
    """Raise if a field the analysis reads is missing, mistyped or not a finite number."""
    config = recorded_config(run)
    fields = [(f"config.{key}", config[key], types) for key, types in CONFIG_FIELDS.items()]
    fields += [(".".join(("summary", *keys)), functools.reduce(operator.getitem, keys, run["summary"]),
                types) for keys, types in SUMMARY_FIELDS.items()]
    for fold in run["per_fold"]:
        fields += [(f"per_fold.{key}", fold[key], types) for key, types in FOLD_FIELDS.items()]
    for name, value, types in fields:
        if isinstance(value, bool) != (types == (bool,)) or not isinstance(value, types):
            raise TypeError(f"{name} is {value!r}")
        if isinstance(value, NUMBER) and not isinstance(value, bool) and not math.isfinite(
                float(value)):
            raise ValueError(f"{name} is {value!r}")


def refuse_unless_only_tables(path: Path) -> None:
    """Refuse to let --overwrite delete a path holding anything this command did not write."""
    if not (path.exists() or path.is_symlink()):
        return
    if path.is_symlink() or not path.is_dir():
        raise SystemExit(f"{path} is not a directory of sensitivity tables; refusing to replace it")
    tables = {f"{table}.tsv" for table in TABLES}
    others = sorted(p.name for p in path.iterdir()
                    if p.name not in tables or p.is_symlink() or not p.is_file())
    if others:
        raise SystemExit(f"{path} holds more than sensitivity tables ({', '.join(others[:5])}); "
                         "refusing to replace it")


def _cell(value: Any) -> Any:
    return json.dumps(value) if isinstance(value, (list, tuple, dict)) else value


def build_tables(analysis: dict[str, Any],
                 unreadable: list[dict[str, Any]] = ()) -> dict[str, pd.DataFrame]:
    """One row per study, per sensitivity row and per run left out."""
    floors, rows, skipped = [], [], []
    labels = [study["label"] for study in analysis["studies"]]
    label_fields = list(labels[0]) if labels else list(LABEL_FIELDS)
    for study in analysis["studies"]:
        prefix = {"study": study["study"], **study["label"]}
        floor = study["floor"] or {}
        floors.append({**prefix, "reference_cv_run_id": study["reference"],
                       **{field: floor.get(field) for field in FLOOR_FIELDS},
                       "floor_problem": study["floor_problem"]})
        rows += [{**prefix, **row} for row in study["rows"]]
        skipped += [{"study": study["study"], **entry} for entry in study["skipped"]]
    skipped += [{"study": None, **entry} for entry in [*analysis["unusable"], *unreadable]]
    tables = {
        "noise_floors": pd.DataFrame(floors, columns=[
            "study", *label_fields, "reference_cv_run_id", *FLOOR_FIELDS, "floor_problem"]),
        "sensitivity_rows": pd.DataFrame(rows, columns=["study", *label_fields, *ROW_FIELDS]),
        "skipped_runs": pd.DataFrame(skipped, columns=["study", "cv_run_id", "reason"]),
    }
    return {name: table.map(_cell) for name, table in tables.items()}


def write_tables(tables: dict[str, pd.DataFrame], out_dir: Path) -> None:
    for name, table in tables.items():
        table.to_csv(out_dir / f"{name}.tsv", sep="\t", index=False)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cv_dir = _resolve_repo_path(args.cv_dir)
    out_dir = _resolve_repo_path(args.output_dir)
    if cv_dir.resolve().is_relative_to(out_dir.resolve()):
        raise SystemExit(f"--output-dir {out_dir} holds the CV results; replacing it would "
                         "delete them")
    if args.overwrite:
        for path in (out_dir, out_dir.with_name(out_dir.name + ".previous")):
            refuse_unless_only_tables(path)
    results, unreadable = load_cv_results(cv_dir)
    if not results and not unreadable:
        raise SystemExit(f"no cv_results.json under {cv_dir}")
    analysis = analyse(results)
    tables = build_tables(analysis, unreadable)
    out_dir = publish_directory(out_dir,
                                lambda staging: write_tables(tables, staging), args.overwrite)
    verdicts = Counter(row["verdict"] for s in analysis["studies"] for row in s["rows"])
    print(f"{len(results)} CV results, {len(analysis['studies'])} studies, "
          f"{len(tables['sensitivity_rows'])} sensitivity rows, "
          f"{len(tables['skipped_runs'])} runs left out")
    print("verdicts: " + ", ".join(f"{name} {count}" for name, count in sorted(
        verdicts.items(), key=lambda item: str(item[0]))))
    print(f"wrote {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

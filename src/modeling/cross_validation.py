"""Flat specimen-grouped cross-validation over the tile classifier."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from dataclasses import asdict, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from src.modeling.specimen_groups import specimen_of
from src.modeling.tile_index import _resolve_repo_path

if TYPE_CHECKING:
    from src.modeling.cut_exclusions import CutExclusions
    from src.modeling.train_tile_classifier import TrainingConfig

LOG = logging.getLogger(__name__)
REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_FOLD_MANIFEST = "data/splits/fold_manifest.json"
DEFAULT_CV_OUTPUT_DIR = "data/tile_classifier_cv"
EVALUATION_DESIGN = "flat_grouped_{k}fold"
SPREAD_NOTE = "spread is a range over {k} non-independent folds, not a confidence interval"
PER_FOLD_METRICS = ("auprc", "roc_auc", "f1", "precision", "recall", "accuracy",
                    "balanced_accuracy", "mcc")


def load_fold_manifest(path: str | Path = DEFAULT_FOLD_MANIFEST) -> dict[str, Any]:
    """Read the fold manifest, refusing stale per-fold split files."""
    manifest_path = _resolve_repo_path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for fold in manifest["folds"]:
        split_path = _resolve_repo_path(fold["split_manifest_path"])
        if not split_path.exists():
            raise ValueError(f"fold {fold['fold']}: {split_path} does not exist")
        digest = hashlib.sha256(split_path.read_bytes()).hexdigest()
        if digest != fold["split_manifest_sha256"]:
            raise ValueError(
                f"fold {fold['fold']}: {fold['split_manifest_path']} does not match the "
                "hash recorded in the fold manifest; regenerate both together"
            )
    manifest["_sha256"] = hashlib.sha256(manifest_path.read_bytes()).hexdigest()
    manifest["_path"] = _path_relative_to_repo(manifest_path)
    return manifest


def fold_config(
    base: "TrainingConfig", fold_manifest: dict[str, Any], fold: int
) -> "TrainingConfig":
    """Point the base configuration at one fold's split manifest."""
    from src.modeling.tile_index import DEFAULT_SPLIT_MANIFEST

    if base.split_manifest_path != DEFAULT_SPLIT_MANIFEST:
        raise ValueError(
            f"the base configuration already names {base.split_manifest_path}; "
            "cross-validation sets the split manifest per fold"
        )
    from src.modeling.cut_exclusions import cut_exclusions_recorded_in, describe_cut_exclusions

    manifest_list = cut_exclusions_recorded_in(fold_manifest)
    if manifest_list != base.cut_exclusions():
        raise ValueError(
            f"the fold manifest was built with {describe_cut_exclusions(manifest_list)}, but "
            f"the run uses {describe_cut_exclusions(base.cut_exclusions())}; run with the fold "
            "manifest's list (--cut-exclusions none for the legacy corpus), or use a fold "
            "manifest built with the run's list"
        )
    entry = _fold_entry(fold_manifest, fold)
    # load_fold_manifest already verified this file.
    return replace(base, split_manifest_path=entry["split_manifest_path"],
                   split_manifest_sha256=None)


def scored_prediction_rows(predictions: pd.DataFrame) -> pd.DataFrame:
    """The rows a run scored; files written before ``is_ambiguous`` existed hold only those."""
    if "is_ambiguous" not in predictions:
        return predictions
    flags = predictions["is_ambiguous"].map(
        {True: True, False: False, "True": True, "False": False})
    if flags.isna().any():
        bad = sorted(map(str, predictions.loc[flags.isna(), "is_ambiguous"].unique()))
        raise ValueError(f"is_ambiguous holds values other than True and False: {bad}")
    return predictions.loc[~flags.astype(bool)]


def check_fold_isolation(
    index: pd.DataFrame,
    fold_manifest: dict[str, Any],
    fold: int,
    required_splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict[str, list[str]]:
    """Check that each required split has exactly its assigned specimens."""
    entry = _fold_entry(fold_manifest, fold)
    held_out = set(entry["specimens"])
    inner_val = {f["inner_val_specimen"] for f in fold_manifest["folds"] if f["fold"] != fold}
    all_specimens = {s for f in fold_manifest["folds"] for s in f["specimens"]}
    expected = {
        "test": held_out,
        "val": inner_val,
        "train": all_specimens - held_out - inner_val,
    }
    unknown_splits = set(required_splits) - set(expected)
    if unknown_splits:
        raise ValueError(f"unknown required split(s): {sorted(unknown_splits)}")

    specimens = index["stem"].map(specimen_of)
    sides = pd.DataFrame({"specimen": specimens, "split": index["split"]}).drop_duplicates()
    per_specimen = sides.groupby("specimen")["split"].agg(lambda s: sorted(set(s)))
    straddling = {s: v for s, v in per_specimen.items() if len(v) > 1}
    if straddling:
        raise ValueError(f"fold {fold}: specimen(s) on more than one split: {straddling}")

    found = {
        split: sorted(sides.loc[sides["split"] == split, "specimen"])
        for split in sorted(sides["split"].unique())
    }
    for split in required_splits:
        actual = set(found.get(split, []))
        missing = sorted(expected[split] - actual)
        unexpected = sorted(actual - expected[split])
        if missing or unexpected:
            raise ValueError(
                f"fold {fold}: {split} specimens do not match the fold manifest; "
                f"missing {missing}, unexpected {unexpected}"
            )
    return found


def check_coverage(
    held_out_predictions: dict[int, pd.DataFrame], expected_tile_ids: set[str] | None = None
) -> int:
    """Confirm each scorable tile is held out exactly once, and nothing else is."""
    ids = pd.concat([frame["tile_id"] for frame in held_out_predictions.values()],
                    ignore_index=True)
    duplicated = ids[ids.duplicated()]
    if len(duplicated):
        raise ValueError(
            f"{duplicated.nunique()} tile(s) held out by more than one fold, e.g. "
            f"{duplicated.iloc[0]}"
        )
    if expected_tile_ids is not None:
        held = set(ids)
        missing = sorted(expected_tile_ids - held)
        unexpected = sorted(held - expected_tile_ids)
        if missing or unexpected:
            raise ValueError(
                f"held-out tiles do not match the scorable tiles: {len(missing)} never "
                f"held out {missing[:3]}, {len(unexpected)} not scorable at this size "
                f"and labelling {unexpected[:3]}"
            )
    return int(len(ids))


def run_fold(
    base: "TrainingConfig",
    fold_manifest: dict[str, Any],
    fold: int,
    bootstrap_samples: int = 2000,
) -> dict[str, Any]:
    """Train and evaluate one fold, checking isolation before and after."""
    from src.modeling.evaluate_tile_classifier import evaluate
    from src.modeling.tile_index import load_tile_index
    from src.modeling.train_tile_classifier import input_px_for, train

    config = fold_config(base, fold_manifest, fold)
    # Reject an unsupported size before the index parse.
    input_px_for(config)
    index = load_tile_index(
        split_manifest_path=config.split_manifest_path,
        tile_sizes=(config.tile_size,),
        label_rule=config.label_rule,
        min_oocyte_area_fraction=config.min_oocyte_area_fraction,
        cut_exclusions=config.cut_exclusions(),
    )
    found = check_fold_isolation(index, fold_manifest, fold)
    LOG.info("Fold %d isolated: test %s, val %s", fold, found.get("test"), found.get("val"))
    del index

    result = train(config)
    results = evaluate(
        _resolve_repo_path(config.output_dir) / result.run_id,
        bootstrap_samples=bootstrap_samples,
        num_workers=config.num_workers,
    )
    check_fold_isolation(
        pd.read_csv(_resolve_repo_path(results["predictions_path"])),
        fold_manifest,
        fold,
        required_splits=("val", "test"),
    )
    return results


def cv_run_id(base: "TrainingConfig", fold_manifest_sha256: str, length: int = 8) -> str:
    """Name a CV run by its config and fold manifest."""
    prefix = re.sub(r"_[0-9a-f]+$", "", base.run_id())
    omitted = base.RUN_ID_OMITTED_AT_DEFAULT
    payload = {
        key: value
        for key, value in sorted(asdict(base).items())
        if key not in base.RUN_ID_EXCLUDED
        and key not in ("split_manifest_path", "split_manifest_sha256")
        and not (key in omitted and value == omitted[key])
    }
    payload["fold_manifest_sha256"] = fold_manifest_sha256
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()
    return f"{prefix}_cv_{digest[:length]}"


def fold_summary(results: dict[str, Any], fold: int) -> dict[str, Any]:
    """Summarise one fold's held-out metrics and AUPRC lift."""
    test = results["metrics"]["test"]
    # Scored prevalence, so ambiguous tiles excluded.
    rate = test["trivial_baseline"]["positive_rate"]
    auprc = test["auprc"]
    defined = auprc is not None and rate not in (None, 0)
    summary = {
        "fold": fold,
        "run_id": results["run_id"],
        "n_tiles": test["n_tiles"],
        "n_positive": test["n_positive"],
        "n_slides": test["n_slides"],
        "n_specimens": test["n_specimens"],
        "positive_rate": rate,
        **{name: test.get(name) for name in PER_FOLD_METRICS},
        "auprc_lift": auprc / rate if defined else None,
        "undefined": not defined,
        "trivial_baseline": test["trivial_baseline"],
        "decision_threshold": results["decision_threshold"],
        "threshold_selection": results["threshold_selection"],
        "best_epoch": results.get("best_epoch"),
        "epochs_run": results.get("epochs_run"),
        "val_n_tiles": results["metrics"]["val"]["n_tiles"],
        "val_n_specimens": results["metrics"]["val"]["n_specimens"],
        "is_subset_run": results.get("is_subset_run"),
        "predictions_path": results["predictions_path"],
    }
    return summary


def summarise(values: list[float | None]) -> dict[str, Any]:
    """Summarise the defined values: mean, range and IQR."""
    defined = np.array([v for v in values if v is not None], dtype=float)
    if not len(defined):
        return {"mean": None, "min": None, "max": None, "iqr": [None, None], "n_defined": 0}
    return {
        "mean": float(defined.mean()),
        "min": float(defined.min()),
        "max": float(defined.max()),
        "iqr": [float(np.percentile(defined, 25)), float(np.percentile(defined, 75))],
        "n_defined": int(len(defined)),
    }


def aggregate(
    base: "TrainingConfig",
    fold_manifest: dict[str, Any],
    fold_results: dict[int, dict[str, Any]],
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Combine per-fold evaluations into the cross-validation result."""
    k = fold_manifest["n_folds"]
    expected = {f["fold"] for f in fold_manifest["folds"]}
    missing = sorted(expected - set(fold_results))
    if missing and not allow_partial:
        raise ValueError(f"results missing for fold(s) {missing}")

    held_out: dict[int, pd.DataFrame] = {}
    held_out_all: dict[int, pd.DataFrame] = {}
    per_fold = []
    for fold in sorted(fold_results):
        results = fold_results[fold]
        entry = _fold_entry(fold_manifest, fold)
        if results.get("split_manifest_sha256") != entry["split_manifest_sha256"]:
            raise ValueError(
                f"fold {fold} was evaluated against a split manifest other than the one "
                "this fold manifest records"
            )
        expected_run_id = fold_config(base, fold_manifest, fold).run_id()
        if results.get("run_id") != expected_run_id:
            raise ValueError(
                f"fold {fold} comes from run {results.get('run_id')}, a different "
                f"configuration from the one being aggregated ({expected_run_id})"
            )
        predictions = pd.read_csv(_resolve_repo_path(results["predictions_path"]))
        check_fold_isolation(
            predictions, fold_manifest, fold, required_splits=("val", "test")
        )
        held_out_all[fold] = predictions.loc[predictions["split"] == "test"]
        held_out[fold] = scored_prediction_rows(held_out_all[fold])
        per_fold.append(fold_summary(results, fold))

    label_rule, area_fraction = scoring_labelling(base, fold_results)
    held_out_specimens = {
        specimen for fold in fold_results for specimen in _fold_entry(fold_manifest, fold)["specimens"]
    }
    expected = scorable_tile_ids(
        fold_manifest, base.tile_size, label_rule, area_fraction,
        specimens=held_out_specimens if missing else None,
        cut_exclusions=base.cut_exclusions(),
    )
    check_coverage(held_out_all)
    n_held_out = check_coverage(held_out, expected)

    return {
        "cv_run_id": cv_run_id(base, fold_manifest["_sha256"]),
        "evaluation_design": EVALUATION_DESIGN.format(k=k),
        "fold_manifest_path": fold_manifest["_path"],
        "fold_manifest_version": fold_manifest["manifest_version"],
        "fold_manifest_sha256": fold_manifest["_sha256"],
        "config": {key: value for key, value in asdict(base).items()
                   if key not in ("split_manifest_path", "split_manifest_sha256")},
        "augmentation": "none (cached embeddings)" if base.embedding_cache_dir else "standard",
        "is_partial": bool(missing),
        "is_subset_run": any(bool(f["is_subset_run"]) for f in per_fold),
        "folds_missing": missing,
        "n_tiles_held_out": n_held_out,
        "per_fold": per_fold,
        "summary": {
            "auprc_lift": summarise([f["auprc_lift"] for f in per_fold]),
            "auprc": summarise([f["auprc"] for f in per_fold]),
            "roc_auc": summarise([f["roc_auc"] for f in per_fold]),
            "f1": summarise([f["f1"] for f in per_fold]),
            "note": SPREAD_NOTE.format(k=len(per_fold)),
        },
    }


def write_cv_results(results: dict[str, Any], output_dir: str | Path = DEFAULT_CV_OUTPUT_DIR) -> Path:
    """Write ``{output_dir}/{cv_run_id}/cv_results.json`` and return its path."""
    path = _resolve_repo_path(output_dir) / results["cv_run_id"] / "cv_results.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return path


def scoring_labelling(
    base: "TrainingConfig", fold_results: dict[int, dict[str, Any]]
) -> tuple[str, float]:
    """Return the labelling all folds were scored under; refuse disagreement."""
    labellings = {
        (
            results.get("label_rule", base.label_rule),
            results.get("eval_min_oocyte_area_fraction", base.min_oocyte_area_fraction),
        )
        for results in fold_results.values()
    }
    if len(labellings) != 1:
        raise ValueError(f"folds were scored under different labellings: {sorted(labellings)}")
    return labellings.pop()


def scorable_tile_ids(
    fold_manifest: dict[str, Any],
    tile_size: int,
    label_rule: str,
    min_oocyte_area_fraction: float,
    specimens: set[str] | None = None,
    cut_exclusions: CutExclusions | None = None,
) -> set[str]:
    """Return every tile scorable at this size and labelling, optionally per specimen;
    ``cut_exclusions`` defaults to the list the fold manifest records."""
    from src.modeling.cut_exclusions import cut_exclusions_recorded_in
    from src.modeling.tile_index import load_tile_index, training_rows

    # Any fold manifest lists every slide.
    index = load_tile_index(
        split_manifest_path=fold_manifest["folds"][0]["split_manifest_path"],
        tile_sizes=(tile_size,),
        label_rule=label_rule,
        min_oocyte_area_fraction=min_oocyte_area_fraction,
        cut_exclusions=(cut_exclusions_recorded_in(fold_manifest) if cut_exclusions is None
                        else cut_exclusions),
    )
    scorable = training_rows(index)
    if specimens is not None:
        scorable = scorable.loc[scorable["stem"].map(specimen_of).isin(specimens)]
    return set(scorable["tile_id"])


def _fold_entry(fold_manifest: dict[str, Any], fold: int) -> dict[str, Any]:
    for entry in fold_manifest["folds"]:
        if entry["fold"] == fold:
            return entry
    raise ValueError(f"fold {fold} is not in the fold manifest")


def _path_relative_to_repo(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return path.as_posix()

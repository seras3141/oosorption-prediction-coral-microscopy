"""Seed noise floors and one-at-a-time sensitivity rows from cross-validation results."""

from __future__ import annotations

import hashlib
import json
import math
import re
import statistics
from collections import defaultdict
from typing import Any

from src.modeling.run_config_defaults import FIELDS_ADDED_LATER

REFERENCE_SEED = 42
SENSITIVE_ABOVE = 2.0
INSENSITIVE_BELOW = 1.0

DEFAULT_LR = {"resnet18": 1e-4, "frozen_encoder": 1e-3}
DEFAULTS: dict[str, Any] = {
    "weight_decay": 1e-4,
    "batch_size": 64,
    "patience": 5,
    "positive_fraction": 0.25,
    "min_oocyte_area_fraction": 0.05,
    "hard_negative_mining": False,
    "head_hidden_dim": 512,
    "head_dropout": 0.25,
    "quadrant_pooling": "mean",
    "oosorption_share": None,
}
SWEPT_PARAMETERS = ("lr", *DEFAULTS)
MINING_SETTINGS = ("warmup_epochs", "hard_negative_pool_fraction", "hard_negative_share")
MINING_ON_DEFAULTS = {"warmup_epochs": 3, "hard_negative_pool_fraction": 0.25,
                      "hard_negative_share": 0.5}
NOT_COMPARED = ("seed", "output_dir")
REQUIRED_CONFIG_FIELDS = (
    "architecture", "encoder_name", "tile_size", "label_rule", "min_oocyte_area_fraction",
    "epochs", "patience", "batch_size", "lr", "weight_decay", "positive_fraction",
    "hard_negative_mining", "warmup_epochs", "hard_negative_pool_fraction", "hard_negative_share",
    "head_hidden_dim", "head_dropout", "seed", "num_workers", "max_train_slides",
    "max_batches_per_epoch", "max_val_tiles", "split_manifest_path", "split_manifest_sha256",
    "embedding_cache_dir", "embedding_cache_sha256", "quadrant_pooling", "excluded_cuts",
    "known_empty_cuts", "cut_exclusions_applied", "oosorption_share", "output_dir",
)
SHA256_HEX = re.compile(r"[0-9a-f]{64}")


def verdict(ratio: float) -> str:
    if ratio > SENSITIVE_ABOVE:
        return "sensitive"
    if ratio >= INSENSITIVE_BELOW:
        return "equivocal"
    return "insensitive"


def recorded_config(results: dict[str, Any]) -> dict[str, Any]:
    """The run's config, with fields older runs predate at the value they trained under."""
    return {**FIELDS_ADDED_LATER, **results["config"]}


def study_context(results: dict[str, Any]) -> dict[str, Any]:
    """What a run shares with every run it may be compared against."""
    config = recorded_config(results)
    context = {
        key: value for key, value in config.items()
        if key not in SWEPT_PARAMETERS and key not in MINING_SETTINGS and key not in NOT_COMPARED
    }
    context["augmentation"] = results.get("augmentation")
    context["fold_manifest_sha256"] = results.get("fold_manifest_sha256")
    return context


def _encoded(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


def study_key(results: dict[str, Any]) -> str:
    return hashlib.sha256(_encoded(study_context(results)).encode()).hexdigest()[:8]


def study_label(results: dict[str, Any]) -> dict[str, Any]:
    """The fields a reader tells studies apart by."""
    config = recorded_config(results)
    return {
        "architecture": config["architecture"],
        "encoder_name": config.get("encoder_name"),
        "tile_size": config["tile_size"],
        "label_rule": config.get("label_rule"),
        "augmentation": results.get("augmentation"),
    }


def is_at_defaults(config: dict[str, Any]) -> bool:
    """Whether every swept parameter sits at its default for the run's architecture."""
    if config["lr"] != DEFAULT_LR.get(config["architecture"]):
        return False
    return all(config[key] == value for key, value in DEFAULTS.items())


def changed_parameters(config: dict[str, Any], reference: dict[str, Any]) -> list[str]:
    """The swept parameters a config changes from the reference; mining's settings ride with it."""
    changed = [key for key in SWEPT_PARAMETERS if config[key] != reference[key]]
    if config["hard_negative_mining"]:
        changed += [key for key in MINING_SETTINGS if config[key] != MINING_ON_DEFAULTS[key]]
    return changed


def _per_fold(results: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {fold["fold"]: fold for fold in results["per_fold"]}


def _evaluation_problem(results: dict[str, Any]) -> str | None:
    """Why a run's evaluation cannot be matched to another's, if it cannot."""
    augmentation, manifest_sha256 = results.get("augmentation"), results.get("fold_manifest_sha256")
    if not isinstance(augmentation, str) or not augmentation:
        return "no augmentation recorded"
    if not isinstance(manifest_sha256, str) or not SHA256_HEX.fullmatch(manifest_sha256):
        return f"fold_manifest_sha256 is not a SHA-256 digest: {manifest_sha256!r}"
    folds = [fold["fold"] for fold in results["per_fold"]]
    if not folds:
        return "no folds"
    if len(set(folds)) < len(folds):
        return f"a fold appears more than once: {sorted(folds)}"
    return None


def _has_undefined_fold(results: dict[str, Any]) -> bool:
    return any(
        fold.get("undefined") or fold.get("auprc") is None or fold.get("auprc_lift") is None
        for fold in results["per_fold"]
    ) or results["summary"]["auprc_lift"]["mean"] is None or results["summary"]["auprc"]["mean"] is None


def _fold_mean_lift(results: dict[str, Any]) -> float:
    return results["summary"]["auprc_lift"]["mean"]


def noise_floor(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Spread of the default configuration's headline numbers over seeds."""
    if len(runs) < 2:
        raise ValueError("a noise floor needs runs at two seeds or more")
    seeds = [recorded_config(run)["seed"] for run in runs]
    if len(set(seeds)) < len(seeds):
        raise ValueError(f"a seed appears more than once: {sorted(seeds)}")
    folds = [_per_fold(run) for run in runs]
    if len({tuple(sorted(f)) for f in folds}) > 1:
        raise ValueError("the seeds' runs cover different folds")
    lifts = [_fold_mean_lift(run) for run in runs]
    auprcs = [run["summary"]["auprc"]["mean"] for run in runs]
    per_fold_sd = {
        fold: statistics.stdev(f[fold]["auprc"] for f in folds) for fold in folds[0]
    }
    if statistics.mean(lifts) == 0:
        raise ValueError("the seeds' mean fold-mean lift is 0")
    noise = max(lifts) - min(lifts)
    return {
        "seeds": sorted(seeds),
        "cv_run_ids": [run_id for _, run_id in sorted(zip(seeds, (r["cv_run_id"] for r in runs)))],
        "fold_mean_lifts": [lift for _, lift in sorted(zip(seeds, lifts))],
        "noise": noise,
        "noise_share_of_mean": noise / statistics.mean(lifts),
        "auprc_range": max(auprcs) - min(auprcs),
        "max_per_fold_seed_sd": max(per_fold_sd.values()),
    }


def sensitivity_row(run: dict[str, Any], reference: dict[str, Any], parameter: str,
                    noise: float | None) -> dict[str, Any]:
    """One run against the reference: the change in fold-mean lift and its verdict."""
    folds, reference_folds = _per_fold(run), _per_fold(reference)
    if sorted(folds) != sorted(reference_folds):
        raise ValueError(f"{run['cv_run_id']} and the reference cover different folds")
    order = sorted(folds)
    delta = _fold_mean_lift(run) - _fold_mean_lift(reference)
    if noise is None:
        ratio = None
    elif noise > 0:
        ratio = abs(delta) / noise
    else:
        ratio = math.inf if delta else 0.0
    return {
        "parameter": parameter,
        "value": recorded_config(run)[parameter],
        "reference_value": recorded_config(reference)[parameter],
        "cv_run_id": run["cv_run_id"],
        "reference_cv_run_id": reference["cv_run_id"],
        "fold_mean_lift": _fold_mean_lift(run),
        "reference_fold_mean_lift": _fold_mean_lift(reference),
        "delta": delta,
        "noise": noise,
        "ratio": ratio,
        "verdict": verdict(ratio) if ratio is not None else None,
        "fold_auprc_deltas": [folds[f]["auprc"] - reference_folds[f]["auprc"] for f in order],
        "best_epochs": [folds[f]["best_epoch"] for f in order],
        "reference_best_epochs": [reference_folds[f]["best_epoch"] for f in order],
        "identical_to_reference": all(
            folds[f]["auprc"] == reference_folds[f]["auprc"]
            and folds[f]["best_epoch"] == reference_folds[f]["best_epoch"]
            for f in order
        ),
        "adopted": False,
    }


def analyse_study(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """The reference, noise floor and rows of one study, and the runs that fit none of them."""
    label = study_label(runs[0])
    skipped: list[dict[str, Any]] = []
    defaults = [run for run in runs if is_at_defaults(recorded_config(run))]
    references = [run for run in defaults if recorded_config(run)["seed"] == REFERENCE_SEED]
    if len(references) != 1:
        reason = ("no seed-42 run at the defaults" if not references
                  else f"{len(references)} seed-42 runs at the defaults")
        return {"label": label, "reference": None, "floor": None, "floor_problem": None, "rows": [],
                "skipped": [{"cv_run_id": run["cv_run_id"], "reason": reason} for run in runs]}
    reference = references[0]
    floor, floor_problem = None, None
    if len(defaults) >= 2:
        try:
            floor = noise_floor(defaults)
        except ValueError as error:
            floor_problem = str(error)
    noise = floor["noise"] if floor else None
    reference_config = recorded_config(reference)
    default_ids = {run["cv_run_id"] for run in defaults}
    rows = []
    for run in runs:
        if run["cv_run_id"] in default_ids:
            continue
        config = recorded_config(run)
        if config["seed"] != REFERENCE_SEED:
            skipped.append({"cv_run_id": run["cv_run_id"],
                            "reason": f"seed {config['seed']} off the defaults"})
            continue
        changed = changed_parameters(config, reference_config)
        if len(changed) != 1:
            skipped.append({"cv_run_id": run["cv_run_id"],
                            "reason": "changes " + ", ".join(changed)})
            continue
        try:
            rows.append(sensitivity_row(run, reference, changed[0], noise))
        except ValueError as error:
            skipped.append({"cv_run_id": run["cv_run_id"], "reason": str(error)})
    return {"label": label, "reference": reference["cv_run_id"], "floor": floor,
            "floor_problem": floor_problem, "rows": rows, "skipped": skipped}


def analyse(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Every study in a set of CV results, and the runs no study can use."""
    studies: dict[str, list[dict[str, Any]]] = defaultdict(list)
    unusable = []
    for run in results:
        config = recorded_config(run)
        missing = [key for key in REQUIRED_CONFIG_FIELDS if key not in config]
        if run.get("is_partial") or run.get("is_subset_run"):
            unusable.append({"cv_run_id": run["cv_run_id"], "reason": "partial or subset run"})
        elif missing:
            unusable.append({"cv_run_id": run["cv_run_id"],
                             "reason": "config lacks " + ", ".join(missing)})
        elif problem := _evaluation_problem(run):
            unusable.append({"cv_run_id": run["cv_run_id"], "reason": problem})
        elif _has_undefined_fold(run):
            unusable.append({"cv_run_id": run["cv_run_id"], "reason": "a fold's AUPRC is undefined"})
        else:
            studies[study_key(run)].append(run)
    contexts = {key: study_context(runs[0]) for key, runs in studies.items()}
    distinguishing = sorted(
        field for field in set().union(*contexts.values())
        if len({_encoded(context.get(field)) for context in contexts.values()}) > 1
    ) if contexts else []
    analyses = []
    for key, runs in sorted(studies.items()):
        analysis = analyse_study(runs)
        analysis["study"] = key
        analysis["label"] = {**analysis["label"],
                             **{field: contexts[key].get(field) for field in distinguishing}}
        analyses.append(analysis)
    return {"studies": analyses, "unusable": unusable}

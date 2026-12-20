"""Seed noise floors and one-at-a-time sensitivity rows."""

from __future__ import annotations

import dataclasses
import statistics
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modeling import sensitivity_analysis as sa
from src.modeling.encoders import DEFAULT_HEAD_DROPOUT, DEFAULT_HEAD_HIDDEN_DIM
from src.modeling.train_tile_classifier import DEFAULT_LR, TrainingConfig


def _config(**overrides):
    config = {
        "architecture": "resnet18", "encoder_name": None, "tile_size": 512, "label_rule": "area",
        "min_oocyte_area_fraction": 0.05, "epochs": 30, "patience": 5, "batch_size": 64,
        "lr": 1e-4, "weight_decay": 1e-4, "positive_fraction": 0.25,
        "hard_negative_mining": False, "warmup_epochs": 0, "hard_negative_pool_fraction": 0.0,
        "hard_negative_share": 0.0, "head_hidden_dim": 512, "head_dropout": 0.25, "seed": 42,
        "num_workers": 7, "quadrant_pooling": "mean", "output_dir": "data/tile_classifier_cv/runs",
        "max_train_slides": None, "max_batches_per_epoch": None, "max_val_tiles": None,
    }
    config.update(overrides)
    return config


def _run(cv_run_id, auprcs, *, rate=0.1, best_epochs=(3, 3), **overrides):
    per_fold = [
        {"fold": fold, "auprc": auprc, "auprc_lift": auprc / rate, "best_epoch": epoch}
        for fold, (auprc, epoch) in enumerate(zip(auprcs, best_epochs), start=1)
    ]
    return {
        "cv_run_id": cv_run_id,
        "config": _config(**overrides),
        "augmentation": "standard",
        "fold_manifest_sha256": "f" * 64,
        "is_partial": False,
        "is_subset_run": False,
        "per_fold": per_fold,
        "summary": {
            "auprc": {"mean": statistics.mean(auprcs)},
            "auprc_lift": {"mean": statistics.mean(a / rate for a in auprcs)},
        },
    }


def _floor_runs():
    return [
        _run("ref", [0.80, 0.90], seed=42),
        _run("s43", [0.81, 0.90], seed=43),
        _run("s44", [0.79, 0.92], seed=44),
    ]


def _only_study(results):
    analysis = sa.analyse(results)
    assert len(analysis["studies"]) == 1
    return analysis["studies"][0]


@pytest.mark.parametrize("ratio, expected", [
    (2.01, "sensitive"), (2.0, "equivocal"), (1.0, "equivocal"), (0.99, "insensitive"),
])
def test_verdict_thresholds(ratio, expected):
    assert sa.verdict(ratio) == expected


def test_defaults_match_the_training_config():
    fields = {f.name: f.default for f in dataclasses.fields(TrainingConfig)}
    assert sa.DEFAULT_LR == DEFAULT_LR
    for key, value in sa.DEFAULTS.items():
        assert fields[key] == value, key
    for key, value in sa.MINING_ON_DEFAULTS.items():
        assert fields[key] == value, key
    assert (sa.DEFAULTS["head_hidden_dim"], sa.DEFAULTS["head_dropout"]) == (
        DEFAULT_HEAD_HIDDEN_DIM, DEFAULT_HEAD_DROPOUT)


def test_noise_floor_is_the_seed_range_of_fold_mean_lift():
    floor = sa.noise_floor(_floor_runs())
    lifts = [8.5, 8.55, 8.55]
    assert floor["seeds"] == [42, 43, 44]
    assert floor["cv_run_ids"] == ["ref", "s43", "s44"]
    assert floor["noise"] == pytest.approx(max(lifts) - min(lifts))
    assert floor["noise_share_of_mean"] == pytest.approx(0.05 / statistics.mean(lifts))
    assert floor["auprc_range"] == pytest.approx(0.005)
    assert floor["max_per_fold_seed_sd"] == pytest.approx(statistics.stdev([0.90, 0.90, 0.92]))


def test_noise_floor_refuses_a_repeated_seed():
    runs = _floor_runs()
    runs[2]["config"]["seed"] = 43
    with pytest.raises(ValueError, match="seed appears more than once"):
        sa.noise_floor(runs)


def test_one_changed_parameter_is_a_row_against_the_floor():
    study = _only_study([*_floor_runs(), _run("lr", [0.70, 0.90], best_epochs=(1, 3), lr=1e-3)])
    assert study["reference"] == "ref"
    [row] = study["rows"]
    assert (row["parameter"], row["value"], row["reference_value"]) == ("lr", 1e-3, 1e-4)
    assert row["delta"] == pytest.approx(-0.5)
    assert row["ratio"] == pytest.approx(0.5 / 0.05)
    assert row["verdict"] == "sensitive"
    assert row["fold_auprc_deltas"] == pytest.approx([-0.10, 0.0])
    assert row["best_epochs"] == [1, 3]
    assert row["reference_best_epochs"] == [3, 3]
    assert row["identical_to_reference"] is False
    assert row["adopted"] is False


def test_a_run_matching_the_reference_fold_for_fold_is_flagged():
    study = _only_study([*_floor_runs(), _run("wd0", [0.80, 0.90], weight_decay=0.0)])
    [row] = study["rows"]
    assert row["identical_to_reference"] is True
    assert row["ratio"] == 0.0


def test_two_changed_parameters_are_skipped_with_the_reason():
    study = _only_study([*_floor_runs(), _run("two", [0.8, 0.9], lr=1e-3, batch_size=32)])
    assert study["rows"] == []
    assert study["skipped"] == [{"cv_run_id": "two", "reason": "changes lr, batch_size"}]


def test_mining_on_at_its_defaults_is_one_parameter():
    mining = dict(hard_negative_mining=True, **sa.MINING_ON_DEFAULTS)
    study = _only_study([*_floor_runs(), _run("mine", [0.8, 0.9], **mining)])
    [row] = study["rows"]
    assert (row["parameter"], row["value"]) == ("hard_negative_mining", True)


def test_mining_on_with_a_changed_setting_is_skipped():
    mining = dict(hard_negative_mining=True, **{**sa.MINING_ON_DEFAULTS, "warmup_epochs": 2})
    study = _only_study([*_floor_runs(), _run("mine2", [0.8, 0.9], **mining)])
    assert study["rows"] == []
    assert study["skipped"][0]["reason"] == "changes hard_negative_mining, warmup_epochs"


def test_a_changed_seed_off_the_defaults_is_skipped():
    study = _only_study([*_floor_runs(), _run("lr43", [0.8, 0.9], lr=1e-3, seed=43)])
    assert study["rows"] == []
    assert study["skipped"] == [{"cv_run_id": "lr43", "reason": "seed 43 off the defaults"}]


def test_the_frozen_arm_has_its_own_default_learning_rate():
    frozen = dict(architecture="frozen_encoder", encoder_name="owkin/phikon-v2", lr=1e-3)
    runs = [_run("fref", [0.8, 0.9], **frozen), _run("f43", [0.8, 0.91], seed=43, **frozen)]
    study = _only_study(runs)
    assert study["reference"] == "fref"
    assert study["floor"]["seeds"] == [42, 43]


def test_a_different_context_is_a_separate_study():
    other = _run("centre", [0.8, 0.9], label_rule="centre")
    analysis = sa.analyse([*_floor_runs(), other])
    assert len(analysis["studies"]) == 2
    by_reference = {s["reference"]: s for s in analysis["studies"]}
    assert set(by_reference) == {"ref", "centre"}


def test_a_study_without_a_seed_42_default_skips_every_run():
    study = _only_study([_run("lr", [0.8, 0.9], lr=1e-3)])
    assert study["reference"] is None
    assert study["skipped"] == [{"cv_run_id": "lr", "reason": "no seed-42 run at the defaults"}]


def test_a_single_seed_gives_rows_without_a_verdict():
    study = _only_study([_run("ref", [0.8, 0.9]), _run("lr", [0.7, 0.9], lr=1e-3)])
    assert study["floor"] is None
    [row] = study["rows"]
    assert (row["ratio"], row["verdict"]) == (None, None)


def test_an_older_config_without_later_fields_joins_the_same_study():
    old = _run("s44", [0.79, 0.92], seed=44)
    del old["config"]["quadrant_pooling"]
    study = _only_study([*_floor_runs()[:2], old])
    assert study["floor"]["seeds"] == [42, 43, 44]


def test_partial_runs_and_incomplete_configs_are_unusable():
    partial = _run("part", [0.8, 0.9], lr=1e-3)
    partial["is_partial"] = True
    bare = _run("bare", [0.8, 0.9])
    del bare["config"]["batch_size"]
    analysis = sa.analyse([*_floor_runs(), partial, bare])
    assert analysis["unusable"] == [
        {"cv_run_id": "part", "reason": "partial or subset run"},
        {"cv_run_id": "bare", "reason": "config lacks batch_size"},
    ]


def test_every_training_config_field_is_required():
    assert set(sa.REQUIRED_CONFIG_FIELDS) == {f.name for f in dataclasses.fields(TrainingConfig)}


@pytest.mark.parametrize("field", ["epochs", "num_workers", "label_rule", "max_val_tiles"])
def test_a_run_missing_a_training_setting_is_unusable(field):
    run = _run("lr", [0.7, 0.9], lr=1e-3)
    del run["config"][field]
    analysis = sa.analyse([*_floor_runs(), run])
    assert analysis["unusable"] == [{"cv_run_id": "lr", "reason": f"config lacks {field}"}]
    assert analysis["studies"][0]["rows"] == []


def test_a_repeated_seed_costs_its_study_the_floor_but_not_the_analysis():
    runs = _floor_runs()
    runs[2]["config"]["seed"] = 43
    elsewhere = [_run(f"o{seed}", [0.8, 0.9 + seed / 1000], seed=seed, tile_size=1024)
                 for seed in (42, 43)]
    analysis = sa.analyse([*runs, _run("lr", [0.7, 0.9], lr=1e-3), *elsewhere])
    by_reference = {s["reference"]: s for s in analysis["studies"]}
    broken, intact = by_reference["ref"], by_reference["o42"]
    assert broken["floor"] is None
    assert "seed appears more than once" in broken["floor_problem"]
    assert broken["rows"][0]["verdict"] is None
    assert intact["floor"]["seeds"] == [42, 43]


def test_a_row_over_other_folds_is_skipped_with_the_reason():
    three_folds = _run("lr", [0.7, 0.9, 0.8], best_epochs=(1, 3, 3), lr=1e-3)
    study = _only_study([*_floor_runs(), three_folds])
    assert study["rows"] == []
    assert study["skipped"] == [
        {"cv_run_id": "lr", "reason": "lr and the reference cover different folds"}]


def test_a_run_with_an_undefined_fold_is_unusable():
    undefined = _run("lr", [0.7, 0.9], lr=1e-3)
    undefined["per_fold"][1].update(auprc=None, auprc_lift=None, undefined=True)
    analysis = sa.analyse([*_floor_runs(), undefined])
    assert analysis["unusable"] == [{"cv_run_id": "lr", "reason": "a fold's AUPRC is undefined"}]
    assert analysis["studies"][0]["rows"] == []


def test_a_zero_noise_floor_still_gives_verdicts():
    runs = [_run(f"s{seed}", [0.8, 0.9], seed=seed) for seed in (42, 43, 44)]
    moved = _run("lr", [0.7, 0.9], lr=1e-3)
    still = _run("wd", [0.8, 0.9], weight_decay=0.0)
    study = _only_study([*runs, moved, still])
    assert study["floor"]["noise"] == 0.0
    rows = {row["parameter"]: row for row in study["rows"]}
    assert (rows["lr"]["ratio"], rows["lr"]["verdict"]) == (float("inf"), "sensitive")
    assert (rows["weight_decay"]["ratio"], rows["weight_decay"]["verdict"]) == (0.0, "insensitive")


def test_a_different_cache_path_or_content_is_a_separate_study():
    cached = dict(embedding_cache_dir="data/cache", embedding_cache_sha256="a" * 64)
    runs = [_run("ref", [0.8, 0.9], **cached), _run("s43", [0.81, 0.9], seed=43, **cached)]
    assert len(sa.analyse(runs)["studies"]) == 1
    for field, value in (("embedding_cache_dir", "data/cache_v2"),
                         ("embedding_cache_sha256", "b" * 64)):
        moved = [runs[0], {**runs[1], "config": {**runs[1]["config"], field: value}}]
        assert len(sa.analyse(moved)["studies"]) == 2, field


def test_labels_name_every_setting_that_tells_studies_apart():
    runs = [_run("a", [0.8, 0.9], label_rule="centre", centre_fraction=0.8, edge_only="out"),
            _run("b", [0.8, 0.9], label_rule="centre", centre_fraction=0.5, edge_only="out"),
            _run("c", [0.8, 0.9], label_rule="centre", centre_fraction=0.8, edge_only="negative")]
    labels = [s["label"] for s in sa.analyse(runs)["studies"]]
    assert len({_key(label) for label in labels}) == 3
    for label in labels:
        assert {"centre_fraction", "edge_only"} <= set(label)
        assert "num_workers" not in label


def _key(label):
    return tuple(sorted((k, str(v)) for k, v in label.items()))


def test_a_run_without_a_mean_auprc_is_unusable():
    run = _run("lr", [0.7, 0.9], lr=1e-3)
    run["summary"]["auprc"]["mean"] = None
    analysis = sa.analyse([*_floor_runs(), run])
    assert analysis["unusable"] == [{"cv_run_id": "lr", "reason": "a fold's AUPRC is undefined"}]


def test_a_zero_mean_lift_is_a_floor_problem_not_a_crash():
    runs = [_run(f"s{seed}", [0.0, 0.0], seed=seed) for seed in (42, 43)]
    study = _only_study(runs)
    assert study["floor"] is None
    assert "mean fold-mean lift is 0" in study["floor_problem"]


@pytest.mark.parametrize("change, reason", [
    (lambda run: run.pop("augmentation"), "no augmentation recorded"),
    (lambda run: run.update(augmentation=""), "no augmentation recorded"),
    (lambda run: run.update(fold_manifest_sha256=None),
     "fold_manifest_sha256 is not a SHA-256 digest: None"),
    (lambda run: run.update(fold_manifest_sha256="manifest"),
     "fold_manifest_sha256 is not a SHA-256 digest: 'manifest'"),
    (lambda run: run.update(fold_manifest_sha256="F" * 64),
     f"fold_manifest_sha256 is not a SHA-256 digest: {'F' * 64!r}"),
    (lambda run: run.update(per_fold=[]), "no folds"),
    (lambda run: run["per_fold"][1].update(fold=1), "a fold appears more than once: [1, 1]"),
])
def test_a_run_whose_evaluation_cannot_be_matched_is_unusable(change, reason):
    run = _run("lr", [0.7, 0.9], lr=1e-3)
    change(run)
    analysis = sa.analyse([*_floor_runs(), run])
    assert analysis["unusable"] == [{"cv_run_id": "lr", "reason": reason}]
    assert analysis["studies"][0]["rows"] == []


def test_two_runs_without_evaluation_fields_are_not_grouped_together():
    runs = _floor_runs()
    for run in runs:
        del run["fold_manifest_sha256"]
    analysis = sa.analyse(runs)
    assert analysis["studies"] == []
    assert len(analysis["unusable"]) == 3


def test_study_ids_are_those_given_before_the_oosorption_share_existed():
    assert sa.study_key(_run("ref", [0.80, 0.90])) == "e8148221"


def test_an_oosorption_share_run_is_compared_with_the_no_share_reference():
    study = _only_study([*_floor_runs(), _run("share", [0.85, 0.95], oosorption_share=0.25)])

    [row] = study["rows"]
    assert (row["parameter"], row["value"], row["reference_value"]) == ("oosorption_share", 0.25, None)

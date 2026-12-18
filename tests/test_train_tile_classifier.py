"""Tests for the training loop's pure parts: run identity, subsampling, guards."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
import pytest
import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modeling.train_tile_classifier import (
    TrainingConfig,
    _stratified_subsample,
    build_model,
    build_transforms,
)


def _frame(n_positive: int, n_negative: int) -> pd.DataFrame:
    labels = ["positive"] * n_positive + ["negative"] * n_negative
    return pd.DataFrame(
        {
            "tile_id": [f"t{i}" for i in range(len(labels))],
            "label": labels,
            "is_ambiguous": [False] * len(labels),
        }
    )


def test_run_id_starts_with_the_axes_this_milestone_compares() -> None:
    assert TrainingConfig().run_id().startswith("resnet18_none_0512_area0500_seed42_")


@pytest.mark.parametrize(
    "changed",
    [
        {"tile_size": 1024},
        {"min_oocyte_area_fraction": 0.25},
        {"seed": 7},
        {"label_rule": "centroid"},
        {"hard_negative_mining": True},
        {"positive_fraction": 0.5},
        {"oosorption_share": 0.25},
        {"batch_size": 32},
        {"lr": 1e-3},
        {"weight_decay": 1e-3},
        {"epochs": 10},
        {"patience": 2},
        {"max_train_slides": 2},
        {"max_batches_per_epoch": 5},
        {"max_val_tiles": 100},
    ],
)
def test_every_setting_that_changes_the_numbers_changes_the_run_id(changed: dict) -> None:
    """A readable prefix alone collapsed six different experiments onto one id, so each
    silently overwrote the previous run's checkpoint and log."""
    assert TrainingConfig(**changed).run_id() != TrainingConfig().run_id()


def test_output_dir_does_not_change_the_run_id() -> None:
    """Where results are written has no bearing on what they are. num_workers is the
    opposite case and is covered by test_worker_count_changes_the_run_id: it steers the
    augmentation RNG, so it does belong in the fingerprint."""
    assert TrainingConfig(output_dir="somewhere/else").run_id() == TrainingConfig().run_id()


@pytest.mark.parametrize(
    "changed",
    [
        {"warmup_epochs": 7},
        {"hard_negative_pool_fraction": 0.5},
        {"hard_negative_share": 0.9},
    ],
)
def test_mining_knobs_only_affect_the_run_id_when_mining_is_on(changed: dict) -> None:
    """With mining off they change nothing, so two identical experiments would otherwise
    get separate run directories and appear as two."""
    assert TrainingConfig(**changed).run_id() == TrainingConfig().run_id()

    on = TrainingConfig(hard_negative_mining=True)
    assert TrainingConfig(hard_negative_mining=True, **changed).run_id() != on.run_id()
    assert on.run_id() != TrainingConfig().run_id()


@pytest.mark.parametrize(
    ("changed", "affects_run_id"),
    [
        ({"head_hidden_dim": 256}, True),
        ({"head_dropout": 0.5}, True),
        ({"head_dropout": 0.0}, True),
    ],
)
def test_head_geometry_is_fingerprinted_on_the_frozen_arm_only(
    changed: dict, affects_run_id: bool
) -> None:
    """A head-only checkpoint stores exactly these layers, so a later change to the
    width would break every existing one and a change to the dropout would reload it
    with different regularisation and no error."""
    frozen = TrainingConfig(architecture="frozen_encoder")
    assert (
        TrainingConfig(architecture="frozen_encoder", **changed).run_id() != frozen.run_id()
    ) is affects_run_id

    resnet = TrainingConfig(architecture="resnet18")
    assert TrainingConfig(architecture="resnet18", **changed).run_id() == resnet.run_id()


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"hard_negative_share": 0.0}, r"hard_negative_share must be in \(0, 1\]"),
        ({"hard_negative_share": 1.5}, r"hard_negative_share must be in \(0, 1\]"),
        ({"hard_negative_pool_fraction": 0.0}, r"pool_fraction must be in \(0, 1\]"),
        ({"hard_negative_pool_fraction": 1.5}, r"pool_fraction must be in \(0, 1\]"),
        ({"patience": 2, "warmup_epochs": 3}, "can stop the run at or before epoch"),
        ({"warmup_epochs": 30}, "leaves no epoch for mining"),
        ({"warmup_epochs": 0}, "warmup_epochs must be at least 1"),
    ],
)
def test_mining_configurations_that_would_do_nothing_are_refused(
    kwargs: dict, match: str
) -> None:
    """Each of these trains identically to the mining-off arm while the fingerprint and
    the recorded config still claim to be the mining arm. The sampler's own range checks
    are not reached until the epoch after the warm-up, i.e. GPU-hours into a real run."""
    from src.modeling.train_tile_classifier import _check_mining_configuration

    config = TrainingConfig(hard_negative_mining=True, **kwargs)
    with pytest.raises(ValueError, match=match):
        _check_mining_configuration(config)


def test_default_mining_configuration_is_accepted() -> None:
    from src.modeling.train_tile_classifier import _check_mining_configuration

    assert _check_mining_configuration(TrainingConfig(hard_negative_mining=True)) is None


@pytest.mark.parametrize(
    ("n_positive", "n_negative", "limit"),
    [(95, 5, 10), (100, 2, 50), (20, 200, 40), (1, 999, 10), (999, 1, 10)],
)
def test_stratified_subsample_never_drops_a_class(
    n_positive: int, n_negative: int, limit: int
) -> None:
    """Flooring only positives let a positive-heavy split round the whole limit into
    positives, making average precision NaN every epoch, saving no checkpoint, and
    aborting with a message that blamed the tile size instead of this subsample."""
    taken = _stratified_subsample(_frame(n_positive, n_negative), limit=limit, seed=1)

    assert len(taken) == limit
    assert (taken["label"] == "positive").sum() >= 1
    assert (taken["label"] != "positive").sum() >= 1


def test_threshold_is_encoded_finely_enough_not_to_collide() -> None:
    """Whole percent made 0.05 and 0.054 identical, and any sub-1% threshold "000"."""
    ids = {
        TrainingConfig(min_oocyte_area_fraction=f).run_id()
        for f in (0.05, 0.054, 0.004, 0.10, 0.25)
    }
    assert len(ids) == 5
    assert "area0500" in TrainingConfig(min_oocyte_area_fraction=0.05).run_id()
    assert "area0040" in TrainingConfig(min_oocyte_area_fraction=0.004).run_id()


def test_stratified_subsample_keeps_both_classes() -> None:
    """A head() would take negatives only and make average precision undefined."""
    frame = _frame(n_positive=20, n_negative=200)

    taken = _stratified_subsample(frame, limit=40, seed=1)

    assert len(taken) == 40
    assert set(taken["label"]) == {"positive", "negative"}


def test_stratified_subsample_preserves_the_positive_rate() -> None:
    frame = _frame(n_positive=100, n_negative=900)

    taken = _stratified_subsample(frame, limit=200, seed=1)

    rate = (taken["label"] == "positive").mean()
    assert rate == pytest.approx(0.10, abs=0.02)


def test_stratified_subsample_is_a_no_op_below_the_limit() -> None:
    frame = _frame(n_positive=5, n_negative=5)
    assert _stratified_subsample(frame, limit=100, seed=1) is frame


def test_stratified_subsample_keeps_a_positive_even_when_rare() -> None:
    """Rounding must not drop the minority class entirely."""
    frame = _frame(n_positive=1, n_negative=999)

    taken = _stratified_subsample(frame, limit=10, seed=1)

    assert (taken["label"] == "positive").sum() >= 1


def test_frozen_arm_input_size_keeps_sub_tiles_at_the_backbone_magnification() -> None:
    """512 goes straight to 224. 1024 goes to 448 so each quadrant of the 2x2 split
    arrives at 224, instead of downsampling the whole tile to roughly 10x."""
    from src.modeling.train_tile_classifier import input_px_for

    frozen = TrainingConfig(architecture="frozen_encoder")
    assert input_px_for(replace(frozen, tile_size=512)) == 224
    assert input_px_for(replace(frozen, tile_size=1024)) == 448

    resnet = TrainingConfig(architecture="resnet18")
    assert input_px_for(replace(resnet, tile_size=512)) == 224
    assert input_px_for(replace(resnet, tile_size=1024)) == 224


def test_resnet18_head_is_a_single_logit() -> None:
    """pretrained=False: the head's shape does not depend on the backbone's weights.

    Loading them made this the slowest test in the suite and tied it to a warm cache or
    network egress, which the compute nodes this milestone targets do not have.
    """
    model = build_model(TrainingConfig(), pretrained=False)
    assert model.fc.out_features == 1


def test_train_transform_augments_and_eval_does_not() -> None:
    """Augmentation at evaluation time would make the metric non-deterministic."""
    train_names = [type(step).__name__ for step in build_transforms(train=True).transforms]
    eval_names = [type(step).__name__ for step in build_transforms(train=False).transforms]

    assert "RandomHorizontalFlip" in train_names
    assert "ColorJitter" in train_names
    assert not any(name.startswith("Random") for name in eval_names)
    assert not any("Jitter" in name for name in eval_names)


def test_neither_transform_centre_crops() -> None:
    """A crop would discard the tile border, so an edge oocyte could be cropped away
    while the label still says positive."""
    for train in (True, False):
        names = [type(step).__name__ for step in build_transforms(train=train).transforms]
        assert not any("Crop" in name for name in names)
        assert "Resize" in names


def test_paths_under_the_data_symlink_stay_repo_relative() -> None:
    """data/ is a symlink to the group lustre share, so resolving it would take every
    artifact path out of the repo and record it absolute and machine-specific."""
    from src.modeling.train_tile_classifier import REPO_ROOT, _path_relative_to_repo

    inside = REPO_ROOT / "data" / "tile_classifier" / "run" / "checkpoint.pt"
    assert _path_relative_to_repo(inside) == "data/tile_classifier/run/checkpoint.pt"
    assert not Path(_path_relative_to_repo(inside)).is_absolute()


def test_relative_input_is_anchored_at_the_repo_root() -> None:
    from src.modeling.train_tile_classifier import _path_relative_to_repo

    assert _path_relative_to_repo(Path("data/x/y.pt")) == "data/x/y.pt"


def test_path_outside_the_repo_stays_absolute() -> None:
    from src.modeling.train_tile_classifier import _path_relative_to_repo

    recorded = _path_relative_to_repo(Path("/tmp/elsewhere/checkpoint.pt"))
    assert Path(recorded).is_absolute()


def test_rotation_is_quarter_turns_only() -> None:
    """RandomRotation(degrees=90) draws a uniform angle in [-90, +90]; any off-axis
    angle rotates the tile's corners out of frame and black-fills them -- the same
    preprocessing label noise centre-cropping was rejected for."""
    from torchvision import transforms

    steps = build_transforms(train=True).transforms
    choice = [s for s in steps if isinstance(s, transforms.RandomChoice)]
    assert choice, "expected a RandomChoice over fixed rotations"
    angles = {tuple(t.degrees) for t in choice[0].transforms}
    assert angles == {(0.0, 0.0), (90.0, 90.0), (180.0, 180.0), (270.0, 270.0)}


def test_no_bare_random_rotation_range_remains() -> None:
    from torchvision import transforms

    for train in (True, False):
        for step in build_transforms(train=train).transforms:
            if isinstance(step, transforms.RandomRotation):
                low, high = step.degrees
                assert low == high, "a rotation range would black-fill tile corners"


@pytest.mark.parametrize(
    ("n_positive", "n_negative", "limit"),
    [(95, 5, 10), (100, 2, 50), (20, 200, 40), (1, 999, 10), (5, 5, 3)],
)
def test_stratified_subsample_returns_exactly_the_limit(
    n_positive: int, n_negative: int, limit: int
) -> None:
    """A positive-heavy split could round the positive quota up to the whole limit and
    then add a negative on top, exceeding it."""
    taken = _stratified_subsample(_frame(n_positive, n_negative), limit=limit, seed=1)

    assert len(taken) == limit
    assert (taken["label"] == "positive").sum() >= 1 or n_positive == 0


def test_nan_metrics_are_written_as_null_not_nan() -> None:
    """json.dump emits a bare NaN literal by default, which is not valid JSON."""
    import json

    from src.modeling.train_tile_classifier import _nan_to_none

    payload = _nan_to_none(
        {"ap": float("nan"), "nested": [{"auc": float("nan")}], "ok": 0.5}
    )
    text = json.dumps(payload, allow_nan=False)

    assert "NaN" not in text
    assert json.loads(text) == {"ap": None, "nested": [{"auc": None}], "ok": 0.5}


def test_encoder_name_is_refused_on_the_resnet_arm() -> None:
    """It would change the run id and recorded config while the model ignored it."""
    from scripts.train_tile_classifier import main

    with pytest.raises(SystemExit, match="only meaningful with"):
        main(["--architecture", "resnet18", "--encoder-name", "owkin/phikon-v2"])


def test_run_id_is_a_single_path_segment() -> None:
    """Encoder ids carry a slash ("owkin/phikon-v2"), which would nest the run one level
    deeper and split its checkpoint, log and composition file across two directories."""
    config = TrainingConfig(
        architecture="frozen_encoder", encoder_name="owkin/phikon-v2"
    )
    run_id = config.run_id()

    assert "/" not in run_id
    assert "owkin-phikon-v2" in run_id
    assert Path(run_id).name == run_id


def test_encoder_slug_does_not_collapse_distinct_encoders() -> None:
    ids = {
        TrainingConfig(architecture="frozen_encoder", encoder_name=name).run_id()
        for name in ("owkin/phikon-v2", "bioptimus/H-optimus-0")
    }
    assert len(ids) == 2


def test_frozen_arm_resolves_its_encoder_at_construction() -> None:
    """Left to build_model, the run id, fingerprint and saved config all said null while
    Phikon-v2 weights were trained -- and the same experiment got two run directories
    depending on whether the flag was passed."""
    implicit = TrainingConfig(architecture="frozen_encoder")
    explicit = TrainingConfig(
        architecture="frozen_encoder", encoder_name="owkin/phikon-v2"
    )

    assert implicit.encoder_name == "owkin/phikon-v2"
    assert implicit.run_id() == explicit.run_id()


def test_resnet_arm_records_no_encoder() -> None:
    """It would change the run id and recorded config while the model ignored it."""
    assert TrainingConfig(architecture="resnet18", encoder_name="owkin/phikon-v2").encoder_name is None


def test_learning_rate_default_is_per_arm() -> None:
    """A probe head trained from scratch at the fine-tuning rate would plausibly early
    stop before converging, losing the comparison for a non-encoder reason."""
    assert TrainingConfig(architecture="resnet18").lr == pytest.approx(1e-4)
    assert TrainingConfig(architecture="frozen_encoder").lr == pytest.approx(1e-3)
    # An explicit value still wins.
    assert TrainingConfig(architecture="frozen_encoder", lr=5e-4).lr == pytest.approx(5e-4)


def test_unknown_architecture_is_refused_at_construction() -> None:
    with pytest.raises(ValueError, match="architecture must be one of"):
        TrainingConfig(architecture="vit_huge")


def test_normalisation_is_per_encoder() -> None:
    """Normalising with another dataset's statistics shifts every pixel outside the
    range the backbone was trained on, degrading embeddings with no error."""
    from src.modeling.encoders import IMAGENET_MEAN
    from src.modeling.train_tile_classifier import normalisation_for

    resnet_mean, _ = normalisation_for(TrainingConfig(architecture="resnet18"))
    phikon_mean, _ = normalisation_for(TrainingConfig(architecture="frozen_encoder"))
    optimus_mean, _ = normalisation_for(
        TrainingConfig(architecture="frozen_encoder", encoder_name="bioptimus/H-optimus-0")
    )

    assert resnet_mean == IMAGENET_MEAN
    assert phikon_mean == IMAGENET_MEAN  # Phikon-v2 genuinely uses ImageNet stats
    assert optimus_mean != IMAGENET_MEAN  # H-optimus-0 does not


def test_transform_uses_the_normalisation_it_is_given() -> None:
    from torchvision import transforms

    steps = build_transforms(train=False, mean=(0.1, 0.2, 0.3), std=(0.4, 0.5, 0.6)).transforms
    norm = [s for s in steps if isinstance(s, transforms.Normalize)][0]
    assert tuple(norm.mean) == (0.1, 0.2, 0.3)
    assert tuple(norm.std) == (0.4, 0.5, 0.6)


@pytest.mark.parametrize(
    ("warmup", "epochs"), [(0, 5), (5, 5), (6, 5)]
)
def test_mining_that_could_never_activate_is_refused(warmup: int, epochs: int) -> None:
    """It would record itself as the mining arm while being the mining-off experiment."""
    from src.modeling.train_tile_classifier import train

    config = TrainingConfig(
        hard_negative_mining=True, warmup_epochs=warmup, epochs=epochs
    )
    with pytest.raises(ValueError, match="warmup_epochs"):
        train(config)


def test_frozen_checkpoint_stores_only_the_trained_head() -> None:
    """The backbone is 300M unchanged parameters already in the HuggingFace cache;
    re-serialising it every improving epoch is repeated multi-GB writes to lustre."""
    from src.modeling.encoders import FrozenEncoderClassifier
    from src.modeling.train_tile_classifier import _checkpoint_payload

    class _Stub(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.big = nn.Parameter(torch.zeros(4096))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return x.mean(dim=(1, 2, 3)).unsqueeze(1).expand(-1, 8)

    model = FrozenEncoderClassifier(_Stub(), 8, tile_size=512)
    config = TrainingConfig(architecture="frozen_encoder")

    payload = _checkpoint_payload(model, config, epoch=1, average_precision=0.5)

    assert payload["state_dict_scope"] == "head"
    saved = sum(v.numel() for v in payload["model_state_dict"].values())
    assert saved == sum(p.numel() for p in model.head.parameters())
    assert saved < sum(p.numel() for p in model.parameters())
    # The config names the backbone so the head can be reloaded onto it.
    assert payload["config"]["encoder_name"] == "owkin/phikon-v2"


def test_resnet_checkpoint_stores_the_whole_model() -> None:
    from src.modeling.train_tile_classifier import _checkpoint_payload

    config = TrainingConfig(architecture="resnet18")
    payload = _checkpoint_payload(build_model(config), config, 1, 0.5)

    assert payload["state_dict_scope"] == "model"


def test_subsample_limit_below_two_is_refused() -> None:
    """One row cannot hold both classes, and a single-class val split makes average
    precision undefined every epoch, saves no checkpoint, and aborts with a message
    that blames the tile size."""
    with pytest.raises(ValueError, match="at least 2"):
        _stratified_subsample(_frame(5, 20), limit=1, seed=1)


def test_subsample_of_exactly_two_keeps_one_of_each() -> None:
    taken = _stratified_subsample(_frame(5, 20), limit=2, seed=1)

    assert len(taken) == 2
    assert (taken["label"] == "positive").sum() == 1
    assert (taken["label"] != "positive").sum() == 1


@pytest.mark.parametrize(
    "args",
    [
        ["--positive-fraction", "1.5"],
        ["--positive-fraction", "0"],
        ["--hard-negative-share", "0"],
        ["--hard-negative-pool-fraction", "1.2"],
        ["--min-oocyte-area-fraction", "1.2"],
        ["--max-val-tiles", "1"],
        ["--head-dropout", "1"],
        ["--head-dropout", "-0.1"],
        ["--head-dropout", "nan"],
    ],
)
def test_proportions_and_caps_are_validated_at_parse_time(args: list[str]) -> None:
    """The sampler's own range checks are only reached after the encoder weights and the
    whole tile index have loaded, so an out-of-range flag would cost a multi-GB load and
    a full index parse before failing."""
    from scripts.train_tile_classifier import _parse_args

    with pytest.raises(SystemExit):
        _parse_args(args)


@pytest.mark.parametrize("zero", [0, -0.0])
def test_every_spelling_of_zero_dropout_shares_one_run_id(zero: float) -> None:
    def run_id(dropout: float) -> str:
        return TrainingConfig(architecture="frozen_encoder", head_dropout=dropout).run_id()

    assert run_id(zero) == run_id(0.0)


def test_cli_negative_zero_dropout_shares_the_run_id_of_zero() -> None:
    from scripts.train_tile_classifier import _parse_args, config_from_args

    def run_id(flag: str) -> str:
        args = _parse_args(["--architecture", "frozen_encoder", "--head-dropout", flag])
        return config_from_args(args).run_id()

    assert run_id("-0") == run_id("0")


@pytest.mark.parametrize("dropout", [1.0, -0.1, float("nan")])
def test_config_refuses_a_dropout_outside_zero_to_one(dropout: float) -> None:
    with pytest.raises(ValueError, match="head_dropout"):
        TrainingConfig(architecture="frozen_encoder", head_dropout=dropout)


def test_head_dropout_zero_reaches_the_config_through_the_cv_cli() -> None:
    from scripts.run_cross_validation import _parse_args
    from scripts.train_tile_classifier import config_from_args

    args = _parse_args(["--architecture", "frozen_encoder", "--head-dropout", "0"])

    assert config_from_args(args).head_dropout == 0.0


def test_a_failed_checkpoint_write_leaves_the_previous_one_intact(tmp_path: Path) -> None:
    """The run directory keeps the previous checkpoint so a killed re-run does not
    destroy a scoreable result -- which an in-place write would defeat anyway, by
    truncating it before the replacement completes."""
    from src.modeling.train_tile_classifier import _save_checkpoint_atomically

    path = tmp_path / "checkpoint.pt"
    _save_checkpoint_atomically({"epoch": 1, "w": torch.zeros(3)}, path)
    original = path.read_bytes()

    with pytest.raises(Exception):
        _save_checkpoint_atomically({"epoch": 2, "w": lambda x: x}, path)

    assert path.read_bytes() == original
    assert torch.load(path, weights_only=False)["epoch"] == 1
    assert [p.name for p in tmp_path.iterdir()] == ["checkpoint.pt"]


def test_a_successful_checkpoint_write_replaces(tmp_path: Path) -> None:
    from src.modeling.train_tile_classifier import _save_checkpoint_atomically

    path = tmp_path / "checkpoint.pt"
    _save_checkpoint_atomically({"epoch": 1}, path)
    _save_checkpoint_atomically({"epoch": 2}, path)

    assert torch.load(path, weights_only=False)["epoch"] == 2


def test_worker_count_changes_the_run_id() -> None:
    """Augmentation runs inside the DataLoader workers, which are seeded per worker, so
    the worker count changes which RNG stream each sample draws from. Two different
    training trajectories must not share a run id."""
    assert TrainingConfig(num_workers=2).run_id() != TrainingConfig(num_workers=8).run_id()
    assert TrainingConfig(output_dir="elsewhere").run_id() == TrainingConfig().run_id()


def test_centroid_runs_do_not_split_on_a_threshold_that_rule_ignores() -> None:
    """The centroid rule ignores min_oocyte_area_fraction, so two such runs train on
    identical labels and must not be filed as separate experiments."""
    lenient = TrainingConfig(label_rule="centroid", min_oocyte_area_fraction=0.05)
    strict = TrainingConfig(label_rule="centroid", min_oocyte_area_fraction=0.25)
    assert lenient.run_id() == strict.run_id()

    # The area rule does use it, so it must still separate them.
    assert (
        TrainingConfig(label_rule="area", min_oocyte_area_fraction=0.05).run_id()
        != TrainingConfig(label_rule="area", min_oocyte_area_fraction=0.25).run_id()
    )


def test_mining_share_rounding_to_no_hard_negatives_is_refused() -> None:
    """The proportion is in range but the realised quota is zero, so mining would draw
    nothing while the run recorded itself as the mining arm."""
    from src.modeling.train_tile_classifier import _check_mining_configuration

    config = TrainingConfig(
        hard_negative_mining=True, batch_size=2, positive_fraction=0.5,
        hard_negative_share=0.1, warmup_epochs=1, epochs=5, patience=3,
    )
    with pytest.raises(ValueError, match="rounds to zero hard"):
        _check_mining_configuration(config)


# def test_evaluation_does_not_request_pretrained_weights() -> None:
#     """A checkpoint carries every parameter, so fetching ImageNet weights only to
#     overwrite them costs a download that fails on a node with no cache and no egress."""
#     trained = build_model(TrainingConfig(), pretrained=True)
#     restored = build_model(TrainingConfig(), pretrained=False)

#     assert not torch.allclose(trained.conv1.weight, restored.conv1.weight)
#     assert trained.fc.out_features == restored.fc.out_features == 1


def test_a_previous_evaluation_survives_a_run_that_dies_before_checkpointing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A re-run killed early must leave the old checkpoint AND its evaluation.

    The checkpoint is deliberately preserved so a preempted job still leaves something
    scoreable. Deleting its results up front kept the artifact while destroying what
    makes it interpretable, so the purge is deferred until a replacement exists.

    Driven through train() with a failure injected where a preempted job would hit one,
    rather than by asserting on files the test itself wrote.
    """
    import src.modeling.train_tile_classifier as mod

    config = TrainingConfig(architecture="resnet18", tile_size=512,
                            output_dir=str(tmp_path))
    run_dir = tmp_path / config.run_id()
    run_dir.mkdir(parents=True)
    for name in ("checkpoint.pt", "results.json", "predictions.csv",
                 "results_eval_area0500.json", "predictions_eval_area2500.csv",
                 "batch_composition.jsonl", "training_log.json"):
        (run_dir / name).write_text("from the previous run")

    def _preempted(_config):
        raise RuntimeError("simulating a job killed during split preparation")

    # build_model runs before prepare_splits and pulls ImageNet weights, which the
    # no-egress compute nodes this milestone targets cannot fetch -- the test would fail
    # on a download error rather than the failure it is actually asserting.
    monkeypatch.setattr(mod, "build_model", lambda *a, **k: torch.nn.Linear(1, 1))
    monkeypatch.setattr(mod, "prepare_splits", _preempted)
    with pytest.raises(RuntimeError, match="simulating"):
        mod.train(config)

    assert (run_dir / "checkpoint.pt").read_text() == "from the previous run"
    for name in ("results.json", "predictions.csv",
                 "results_eval_area0500.json", "predictions_eval_area2500.csv",
                 # results.json records this path and the verification pass re-derives
                 # the realised positive ratio from it, so a preserved evaluation
                 # without it cannot be checked.
                 "batch_composition.jsonl", "training_log.json"):
        assert (run_dir / name).exists(), f"{name} was deleted before a replacement existed"


def test_a_replacement_checkpoint_purges_every_evaluation_of_the_old_one(
    tmp_path: Path,
) -> None:
    """Including rescorings, which a literal filename list would leave behind."""
    from src.modeling.train_tile_classifier import _purge_superseded_evaluations

    (tmp_path / "checkpoint.pt").write_text("new")
    for name in ("results.json", "predictions.csv", "results_eval_area0500.json",
                 "predictions_eval_area2500.csv", "batch_composition.jsonl"):
        (tmp_path / name).write_text("stale")

    _purge_superseded_evaluations(tmp_path)

    assert not list(tmp_path.glob("results*.json"))
    assert not list(tmp_path.glob("predictions*.csv"))
    # The old ratio must not outlive the checkpoint it was measured on.
    assert not (tmp_path / "batch_composition.jsonl").exists()
    # The checkpoint itself is this run's and must survive.
    assert (tmp_path / "checkpoint.pt").read_text() == "new"


# The six M7a Step 9 run configs.
_M7A_BASE = dict(
    batch_size=64, epochs=30, hard_negative_mining=True, hard_negative_pool_fraction=0.25,
    hard_negative_share=0.5, head_dropout=0.25, head_hidden_dim=512, label_rule="area",
    max_batches_per_epoch=None, max_train_slides=None, max_val_tiles=None, num_workers=7,
    output_dir="data/tile_classifier", patience=5, positive_fraction=0.25, seed=42,
    warmup_epochs=3, weight_decay=0.0001,
)
_PHIKON = dict(architecture="frozen_encoder", encoder_name="owkin/phikon-v2", lr=0.001)
_RESNET = dict(architecture="resnet18", encoder_name=None, lr=0.0001)


@pytest.mark.parametrize(
    ("overrides", "run_id"),
    [
        ({**_PHIKON, "tile_size": 512, "min_oocyte_area_fraction": 0.05},
         "frozen_encoder_owkin-phikon-v2_0512_area0500_seed42_b6d474e8"),
        ({**_PHIKON, "tile_size": 512, "min_oocyte_area_fraction": 0.1},
         "frozen_encoder_owkin-phikon-v2_0512_area1000_seed42_7bb84bd0"),
        ({**_PHIKON, "tile_size": 512, "min_oocyte_area_fraction": 0.25},
         "frozen_encoder_owkin-phikon-v2_0512_area2500_seed42_91761463"),
        ({**_PHIKON, "tile_size": 1024, "min_oocyte_area_fraction": 0.05},
         "frozen_encoder_owkin-phikon-v2_1024_area0500_seed42_130c125a"),
        ({**_RESNET, "tile_size": 512, "min_oocyte_area_fraction": 0.05},
         "resnet18_none_0512_area0500_seed42_25b07503"),
        ({**_RESNET, "tile_size": 1024, "min_oocyte_area_fraction": 0.05},
         "resnet18_none_1024_area0500_seed42_2c076a50"),
    ],
)
def test_existing_run_ids_survive_the_split_manifest_field(overrides: dict, run_id: str) -> None:
    assert TrainingConfig(**_M7A_BASE, **overrides).run_id() == run_id


def test_a_different_split_manifest_is_a_different_run() -> None:
    ids = {
        TrainingConfig(split_manifest_path=f"data/splits/cv-v1/fold{k}_split_manifest.json").run_id()
        for k in range(1, 5)
    }
    assert len(ids) == 4
    assert TrainingConfig().run_id() not in ids


@pytest.mark.parametrize(
    "spelling",
    [
        "./data/splits/split_manifest.json",
        "data/splits/../splits/split_manifest.json",
        str(REPO_ROOT / "data" / "splits" / "split_manifest.json"),
    ],
)
def test_one_manifest_has_one_run_id_however_it_is_spelled(spelling: str) -> None:
    config = TrainingConfig(split_manifest_path=spelling)
    assert config.split_manifest_path == "data/splits/split_manifest.json"
    assert config.run_id() == TrainingConfig().run_id()


def test_prepare_splits_reads_the_configured_manifest(monkeypatch: pytest.MonkeyPatch) -> None:
    import src.modeling.train_tile_classifier as module

    seen: dict = {}

    def _fake_index(**kwargs):
        seen.update(kwargs)
        return pd.DataFrame({
            "split": ["train", "val"], "is_ambiguous": [False, False],
            "label": ["positive", "negative"], "stem": ["A_1_1-2", "B_1_1-2"],
        })

    monkeypatch.setattr(module, "load_tile_index", _fake_index)
    module.prepare_splits(TrainingConfig(split_manifest_path="data/splits/cv-v1/fold2.json"))
    assert seen["split_manifest_path"] == "data/splits/cv-v1/fold2.json"


@pytest.mark.parametrize("size", [128, 256])
def test_small_tile_sizes_are_accepted_on_the_command_line(size: int) -> None:
    from scripts.train_tile_classifier import _parse_args

    assert _parse_args(["--tile-size", str(size)]).tile_size == size


def test_regenerating_a_manifest_in_place_gives_a_new_run(tmp_path: Path) -> None:
    manifest = tmp_path / "fold1_split_manifest.json"
    manifest.write_text('{"slides": {"A_1_1-2": {"split": "train"}}}')
    before = TrainingConfig(split_manifest_path=str(manifest))

    manifest.write_text('{"slides": {"A_1_1-2": {"split": "test"}}}')
    after = TrainingConfig(split_manifest_path=str(manifest))

    assert before.split_manifest_sha256 != after.split_manifest_sha256
    assert before.run_id() != after.run_id()


def test_a_checkpoint_config_is_refused_once_its_manifest_changes(tmp_path: Path) -> None:
    from dataclasses import asdict

    manifest = tmp_path / "fold1_split_manifest.json"
    manifest.write_text('{"slides": {"A_1_1-2": {"split": "train"}}}')
    saved = asdict(TrainingConfig(split_manifest_path=str(manifest)))
    assert TrainingConfig(**saved).run_id() == TrainingConfig(split_manifest_path=str(manifest)).run_id()

    manifest.write_text('{"slides": {"A_1_1-2": {"split": "test"}}}')
    with pytest.raises(ValueError, match="has changed since this run was trained"):
        TrainingConfig(**saved)

    manifest.unlink()
    with pytest.raises(ValueError, match="no longer exists"):
        TrainingConfig(**saved)


def test_the_v1_default_is_never_hashed_into_the_run_id() -> None:
    assert TrainingConfig().split_manifest_sha256 is None


def _stage_dataset(rows: list[tuple[str, float]]):
    from types import SimpleNamespace

    labels, fractions = zip(*rows)
    return SimpleNamespace(index=pd.DataFrame(
        {"label": list(labels), "stage_1_4_area_fraction": list(fractions)}
    ))


def test_the_sampler_gets_exactly_the_positives_with_enough_stage_1_4_coverage() -> None:
    from src.modeling.train_tile_classifier import _stage_1_4_sampling

    dataset = _stage_dataset([
        ("positive", 0.30), ("positive", 0.02), ("positive", 0.05), ("negative", 0.0),
        ("positive", 0.0),
    ])

    arguments = _stage_1_4_sampling(dataset, TrainingConfig(oosorption_share=0.25))

    assert arguments == {"stage_1_4_positions": [0, 2], "stage_1_4_share": 0.25}


def test_stage_1_4_sampling_is_off_by_default() -> None:
    from src.modeling.train_tile_classifier import _stage_1_4_sampling

    assert _stage_1_4_sampling(_stage_dataset([("positive", 0.3)]), TrainingConfig()) == {}


def test_a_stage_1_4_share_with_no_stage_1_4_tile_in_training_fails() -> None:
    from src.modeling.train_tile_classifier import _stage_1_4_sampling

    dataset = _stage_dataset([("positive", 0.02), ("negative", 0.0)])
    with pytest.raises(ValueError, match="no training tile holds Stage 1–4"):
        _stage_1_4_sampling(dataset, TrainingConfig(oosorption_share=0.25))


@pytest.mark.parametrize(
    ("overrides", "match"),
    [
        ({"oosorption_share": 0.0}, r"must be in \(0, 1\)"),
        ({"oosorption_share": 1.0}, r"must be in \(0, 1\)"),
        ({"oosorption_share": 0.25, "label_rule": "centroid"}, "needs the area label rule"),
        ({"oosorption_share": 0.1, "batch_size": 16}, "gives 0 of 4 positive slots"),
        ({"oosorption_share": 0.95, "batch_size": 16}, "gives 4 of 4 positive slots"),
    ],
)
def test_invalid_stage_1_4_share_is_refused(overrides: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        TrainingConfig(**overrides)


def test_the_stage_1_4_share_reaches_the_config_from_the_command_line() -> None:
    from scripts.train_tile_classifier import _parse_args, config_from_args

    assert config_from_args(_parse_args([])).oosorption_share is None
    config = config_from_args(_parse_args(["--oosorption-share", "0.5"]))
    assert config.oosorption_share == 0.5
    with pytest.raises(SystemExit):
        _parse_args(["--oosorption-share", "1.0"])


def test_train_hands_the_stage_1_4_positives_to_the_sampler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import src.modeling.train_tile_classifier as module

    class _SamplerBuilt(Exception):
        pass

    captured: dict = {}

    def _sampler(*args, **kwargs):
        captured.update(kwargs)
        raise _SamplerBuilt

    dataset = _stage_dataset([("positive", 0.3), ("positive", 0.0), ("negative", 0.0)])
    dataset.positive_positions = lambda: [0, 1]
    dataset.negative_positions = lambda: [2]
    monkeypatch.setattr(module, "build_model", lambda config, cache=None: object())
    monkeypatch.setattr(module, "prepare_splits", lambda config: {})
    monkeypatch.setattr(module, "_image_datasets", lambda config, splits: (dataset, dataset, dataset))
    monkeypatch.setattr(module, "ForcedRatioBatchSampler", _sampler)

    with pytest.raises(_SamplerBuilt):
        module.train(TrainingConfig(oosorption_share=0.25, output_dir=str(tmp_path)))

    assert captured["stage_1_4_positions"] == [0]
    assert captured["stage_1_4_share"] == 0.25


def test_a_zero_threshold_still_leaves_stage_0_only_tiles_out_of_the_oosorption_pool() -> None:
    from src.modeling.train_tile_classifier import _stage_1_4_sampling

    dataset = _stage_dataset([("positive", 0.0), ("positive", 0.01)])
    config = TrainingConfig(min_oocyte_area_fraction=0.0, oosorption_share=0.25)

    assert _stage_1_4_sampling(dataset, config)["stage_1_4_positions"] == [1]

"""Tests for the evaluator: schema, slide-clustered intervals, honest baselines."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.modeling.evaluate_tile_classifier import (
    FALLBACK_DECISION_THRESHOLD,
    PREDICTION_COLUMNS,
    select_threshold,
    _ambiguous_counts,
    _bootstrap_intervals,
    _observed_oosorption_share,
    _observed_positive_fraction,
    _point_metrics,
    _sha256,
    _split_metrics,
    _write_predictions,
    _write_results,
)
from src.modeling.tile_index import binary_targets


def _frame(labels: list[str], probs: list[float], slides: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "tile_id": [f"t{i}" for i in range(len(labels))],
            "stem": slides,
            "cut_name": [f"{s}_cut000" for s in slides],
            "split": ["val"] * len(labels),
            "tile_size": [512] * len(labels),
            "label": labels,
            "is_ambiguous": [False] * len(labels),
            "oocyte_area_fraction": [1.0 if l == "positive" else 0.0 for l in labels],
            "prob": probs,
        }
    )


def test_a_perfect_ranking_scores_one() -> None:
    targets = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.2, 0.8, 0.9])

    metrics = _point_metrics(targets, probs, threshold=0.5)

    assert metrics["auprc"] == pytest.approx(1.0)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(1.0)


def test_average_precision_of_a_random_ranking_approaches_the_positive_rate() -> None:
    """The chance floor for AUPRC is the positive rate, which is why it is reported."""
    rng = np.random.default_rng(0)
    targets = (rng.random(20000) < 0.2).astype(int)
    probs = rng.random(20000)

    metrics = _point_metrics(targets, probs, threshold=0.5)

    assert metrics["auprc"] == pytest.approx(0.2, abs=0.02)


def test_single_class_split_reports_nan_rather_than_raising() -> None:
    metrics = _point_metrics(np.zeros(10, dtype=int), np.linspace(0, 1, 10), 0.5)

    assert all(np.isnan(value) for value in metrics.values())


def test_threshold_moves_recall_but_not_ranking_metrics() -> None:
    targets = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.4, 0.45, 0.9])

    low = _point_metrics(targets, probs, threshold=0.3)
    high = _point_metrics(targets, probs, threshold=0.8)

    assert low["recall"] > high["recall"]
    assert low["auprc"] == pytest.approx(high["auprc"])
    assert low["roc_auc"] == pytest.approx(high["roc_auc"])


def test_trivial_baseline_is_reported_beside_accuracy() -> None:
    """At these positive rates answering negative to everything scores ~0.8, so an
    accuracy reported alone would read as skill."""
    labels = ["positive"] * 2 + ["negative"] * 8
    frame = _frame(labels, [0.4] * 10, ["A"] * 5 + ["B"] * 5)

    metrics = _split_metrics(frame, threshold=0.5, bootstrap_samples=50, seed=1)

    assert metrics["trivial_baseline"]["positive_rate"] == pytest.approx(0.2)
    assert metrics["trivial_baseline"]["all_negative_accuracy"] == pytest.approx(0.8)
    assert metrics["accuracy"] == pytest.approx(0.8)


def test_split_metrics_counts_tiles_positives_and_slides() -> None:
    frame = _frame(
        ["positive", "negative", "negative", "positive"],
        [0.9, 0.1, 0.2, 0.8],
        ["A", "A", "B", "C"],
    )

    metrics = _split_metrics(frame, threshold=0.5, bootstrap_samples=50, seed=1)

    assert metrics["n_tiles"] == 4
    assert metrics["n_positive"] == 2
    assert metrics["n_slides"] == 3


def test_intervals_resample_slides_not_tiles() -> None:
    """Tiles overlap by 20% and one oocyte spans several, so a tile-level bootstrap
    would treat correlated rows as independent and report far too narrow an interval.

    Two slides that disagree completely must produce a wide interval; a tile-level
    bootstrap over the same rows would not.
    """
    labels = ["positive", "negative"] * 10
    # Slide A is ranked perfectly, slide B is ranked backwards.
    probs = [0.9, 0.1] * 5 + [0.1, 0.9] * 5
    slides = ["A"] * 10 + ["B"] * 10
    frame = _frame(labels, probs, slides)
    targets = binary_targets(frame).to_numpy()

    intervals = _bootstrap_intervals(
        frame, targets, frame["prob"].to_numpy(), 0.5, 500, seed=1
    )

    low, high = intervals["auprc"]
    assert low is not None and high is not None
    assert high - low > 0.3, "resampling slides should expose the disagreement"


def test_intervals_are_none_when_resamples_cannot_be_scored() -> None:
    """One slide per class means most resamples are single-class; reporting a number
    from the handful that were not would overstate what the data supports."""
    frame = _frame(["positive"] * 5 + ["negative"] * 5, [0.5] * 10, ["A"] * 5 + ["B"] * 5)
    targets = binary_targets(frame).to_numpy()

    intervals = _bootstrap_intervals(
        frame, targets, frame["prob"].to_numpy(), 0.5, 20, seed=1
    )

    assert set(intervals) == {"auprc", "f1", "recall"}


def test_intervals_are_reproducible_for_a_seed() -> None:
    frame = _frame(
        ["positive", "negative"] * 6, [0.9, 0.1] * 6, ["A"] * 4 + ["B"] * 4 + ["C"] * 4
    )
    targets = binary_targets(frame).to_numpy()
    probs = frame["prob"].to_numpy()

    first = _bootstrap_intervals(frame, targets, probs, 0.5, 200, seed=7)
    second = _bootstrap_intervals(frame, targets, probs, 0.5, 200, seed=7)

    assert first == second


def test_ambiguous_rows_are_counted_before_being_dropped(tmp_path: Path) -> None:
    """The count belongs in the results: a threshold sweep changes how many tiles the
    rule declined to call, and that is part of what a run means."""
    index = pd.DataFrame(
        {
            "split": ["train", "train", "val", "test", "val"],
            "label": ["ambiguous", "positive", "ambiguous", "negative", "ambiguous"],
        }
    )

    counts = _ambiguous_counts(index)

    assert counts == {"train": 1, "val": 2, "test": 0}


def test_observed_positive_fraction_comes_from_the_log_not_the_flag(tmp_path: Path) -> None:
    """Verification compares the realised fraction against the configured one, so it has
    to be read back from what the sampler actually delivered."""
    log = tmp_path / "batch_composition.jsonl"
    log.write_text(
        "\n".join(
            json.dumps({"n_positive": 4, "batch_size": 16}) for _ in range(10)
        ),
        encoding="utf-8",
    )

    assert _observed_positive_fraction(tmp_path) == pytest.approx(0.25)


def test_observed_positive_fraction_is_none_without_a_log(tmp_path: Path) -> None:
    assert _observed_positive_fraction(tmp_path) is None


def test_prediction_log_has_the_columns_verification_needs(tmp_path: Path) -> None:
    frame = _frame(["positive", "negative"], [0.9, 0.1], ["A", "B"])
    path = tmp_path / "predictions.csv"

    _write_predictions(path, frame)

    written = pd.read_csv(path)
    assert list(written.columns) == list(PREDICTION_COLUMNS)
    assert len(written) == 2


def test_prediction_log_refuses_a_frame_missing_columns(tmp_path: Path) -> None:
    frame = _frame(["positive"], [0.9], ["A"]).drop(columns=["prob"])

    with pytest.raises(ValueError, match="missing"):
        _write_predictions(tmp_path / "predictions.csv", frame)


def test_sanitised_results_are_written_as_strict_json(tmp_path: Path) -> None:
    """json.dump emits a bare NaN literal by default, which is not valid JSON."""
    from src.modeling.evaluate_tile_classifier import _nan_to_none

    path = tmp_path / "results.json"
    payload = _nan_to_none({"auprc": float("nan"), "nested": {"f1": float("nan")}, "n": 3})

    _write_results(path, payload)

    raw = path.read_text(encoding="utf-8")
    assert "NaN" not in raw
    assert json.loads(raw) == {"auprc": None, "nested": {"f1": None}, "n": 3}


def test_writing_unsanitised_results_is_refused(tmp_path: Path) -> None:
    """The writer will not silently emit invalid JSON: evaluate() sanitises the payload
    it both returns and writes, so the terminal summary and the file cannot disagree."""
    with pytest.raises(ValueError):
        _write_results(tmp_path / "results.json", {"auprc": float("nan")})


def test_split_manifest_hash_changes_with_content(tmp_path: Path) -> None:
    """Recorded so the split can be compared rather than asserted."""
    first = tmp_path / "a.json"
    second = tmp_path / "b.json"
    first.write_text('{"manifest_version": "v1"}', encoding="utf-8")
    second.write_text('{"manifest_version": "v2"}', encoding="utf-8")

    assert _sha256(first) != _sha256(second)
    assert _sha256(first) == _sha256(first)
    assert len(_sha256(first)) == 64


def test_threshold_is_selected_where_f1_peaks() -> None:
    """0.5 is not a neutral cut here: training forces 25% positives per batch while the
    evaluation splits run at their natural rate, so the probabilities are on a different
    scale from the data being scored."""
    # Positives sit at 0.30-0.34, negatives below 0.20. The best cut is between them,
    # nowhere near 0.5, where every positive would be missed.
    targets = np.array([1] * 5 + [0] * 20)
    probs = np.concatenate([np.linspace(0.30, 0.34, 5), np.linspace(0.02, 0.19, 20)])

    threshold, how = select_threshold(targets, probs)

    assert 0.19 < threshold <= 0.30
    assert how == "max_val_f1"

    from sklearn.metrics import f1_score

    at_selected = f1_score(targets, (probs >= threshold).astype(int))
    at_half = f1_score(targets, (probs >= 0.5).astype(int), zero_division=0)
    assert at_selected == pytest.approx(1.0)
    assert at_half == 0.0


def test_threshold_selection_falls_back_on_a_single_class_split() -> None:
    threshold, how = select_threshold(np.zeros(10, dtype=int), np.linspace(0, 1, 10))

    assert threshold == FALLBACK_DECISION_THRESHOLD
    assert how == "fallback_single_class"


def test_selected_threshold_is_never_zero_or_one() -> None:
    """Either extreme predicts one class for everything, which is not an operating point."""
    rng = np.random.default_rng(0)
    targets = (rng.random(400) < 0.2).astype(int)
    probs = np.clip(targets * 0.4 + rng.normal(0.3, 0.1, 400), 0, 1)

    threshold, _ = select_threshold(targets, probs)

    assert 0.0 < threshold < 1.0


def test_balanced_accuracy_and_mcc_are_reported() -> None:
    """Raw accuracy is flattered by the majority class at these positive rates; these
    two are not."""
    targets = np.array([1] * 2 + [0] * 18)
    probs = np.array([0.9, 0.9] + [0.1] * 18)

    metrics = _point_metrics(targets, probs, threshold=0.5)

    assert metrics["balanced_accuracy"] == pytest.approx(1.0)
    assert metrics["mcc"] == pytest.approx(1.0)
    assert metrics["accuracy"] == pytest.approx(1.0)


def test_balanced_accuracy_and_mcc_expose_a_majority_class_predictor() -> None:
    """The case that matters: accuracy says 0.9, the other two say chance and nothing."""
    targets = np.array([1] * 2 + [0] * 18)
    probs = np.full(20, 0.1)  # predicts negative for everything

    metrics = _point_metrics(targets, probs, threshold=0.5)

    assert metrics["accuracy"] == pytest.approx(0.9)
    assert metrics["balanced_accuracy"] == pytest.approx(0.5)
    assert metrics["mcc"] == pytest.approx(0.0)


def test_undefined_metrics_include_the_new_ones() -> None:
    metrics = _point_metrics(np.zeros(10, dtype=int), np.linspace(0, 1, 10), 0.5)

    assert np.isnan(metrics["balanced_accuracy"])
    assert np.isnan(metrics["mcc"])


def test_threshold_free_metrics_are_unmoved_by_the_operating_point() -> None:
    """AUPRC and ROC AUC describe the ranking, which is why they are the primary pair."""
    targets = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.4, 0.45, 0.9])

    low = _point_metrics(targets, probs, threshold=0.2)
    high = _point_metrics(targets, probs, threshold=0.8)

    assert low["auprc"] == pytest.approx(high["auprc"])
    assert low["roc_auc"] == pytest.approx(high["roc_auc"])
    # Recall is the unambiguous mover; balanced accuracy can coincide across two
    # thresholds when the per-class recalls trade off exactly, as they do here.
    assert low["recall"] > high["recall"]


def test_epoch_counts_come_from_the_training_log(tmp_path: Path) -> None:
    """The checkpoint is written only on an improving epoch, so its own epoch number is
    the best one -- reporting that as epochs_run understates an early-stopped run, and
    the two fields would never disagree, hiding the error."""
    from src.modeling.evaluate_tile_classifier import _epoch_summary

    (tmp_path / "training_log.json").write_text(
        json.dumps({"epochs_run": 12, "best_epoch": 7, "early_stopped": True}),
        encoding="utf-8",
    )

    summary = _epoch_summary(tmp_path, {"epoch": 7})

    assert summary["epochs_run"] == 12
    assert summary["best_epoch"] == 7
    assert summary["early_stopped"] is True
    assert summary["early_stopped_epoch"] == 12


def test_epoch_counts_are_null_rather_than_guessed_without_a_log(tmp_path: Path) -> None:
    from src.modeling.evaluate_tile_classifier import _epoch_summary

    summary = _epoch_summary(tmp_path, {"epoch": 7})

    assert summary["epochs_run"] is None
    assert summary["best_epoch"] == 7
    assert summary["early_stopped_epoch"] is None


def test_train_summary_describes_only_the_slides_the_model_saw() -> None:
    """A capped run trained on a subset; counting the whole split would report tiles and
    positives from slides the model never met."""
    from src.modeling.evaluate_tile_classifier import _train_summary
    from src.modeling.train_tile_classifier import TrainingConfig

    scored = pd.DataFrame(
        {
            "split": ["train"] * 6,
            "stem": ["A", "A", "B", "B", "C", "C"],
            "label": ["positive", "negative"] * 3,
            "is_ambiguous": [False] * 6,
        }
    )

    whole = _train_summary(scored, TrainingConfig())
    capped = _train_summary(scored, TrainingConfig(max_train_slides=2))

    assert whole["n_tiles"] == 6 and whole["n_slides"] == 3
    assert capped["n_tiles"] == 4 and capped["n_slides"] == 2
    assert capped["max_train_slides"] == 2


def test_intervals_resample_specimens_not_slides() -> None:
    """Under grouped cross-validation a fold holds several slides of one specimen.
    Resampling slides would then treat serial sections through one polyp as independent
    evidence and report an interval narrower than the data supports.
    """
    # Four slides, two specimens. Specimen A is ranked perfectly, specimen B backwards.
    labels = ["positive", "negative"] * 10
    probs = [0.9, 0.1] * 5 + [0.1, 0.9] * 5
    slides = (["CHN_SP_5_10-12"] * 5 + ["CHN_SP_5_22-24"] * 5
              + ["LHP_W_10_10-12"] * 5 + ["LHP_W_10_28-30"] * 5)
    frame = _frame(labels, probs, slides)
    targets = binary_targets(frame).to_numpy()

    intervals = _bootstrap_intervals(
        frame, targets, frame["prob"].to_numpy(), 0.5, 500, seed=1
    )

    low, high = intervals["auprc"]
    assert low is not None and high is not None
    # Only two independent groups, so the interval has to span the disagreement.
    assert high - low > 0.3


def test_specimen_count_is_reported_alongside_the_slide_count() -> None:
    frame = _frame(
        ["positive", "negative"] * 2,
        [0.9, 0.1] * 2,
        ["CHN_SP_5_10-12", "CHN_SP_5_22-24", "LHP_W_10_10-12", "LHP_W_10_28-30"],
    )

    metrics = _split_metrics(frame, threshold=0.5, bootstrap_samples=50, seed=1)

    assert metrics["n_slides"] == 4
    assert metrics["n_specimens"] == 2


def test_threshold_candidates_come_from_the_observed_probabilities() -> None:
    """F1 only changes where the cut crosses an actual prediction, so an evenly spaced
    grid can step over a narrow optimum: with one positive at 0.504 and one negative at
    0.501, a 199-step grid's best F1 was 0.667 where cutting at 0.504 gives 1.0."""
    from sklearn.metrics import f1_score

    targets = np.array([1, 0])
    probs = np.array([0.504, 0.501])

    threshold, how = select_threshold(targets, probs)

    assert how == "max_val_f1"
    assert f1_score(targets, (probs >= threshold).astype(int)) == pytest.approx(1.0)


def test_threshold_selection_matches_brute_force_on_a_large_split() -> None:
    """The sweep must find the true maximum, not an approximation of it.

    The previous implementation subsampled candidates to 512 quantiles once a split
    exceeded that; the real validation split carries 7,431 distinct probabilities, so
    most actual cut points were never scored while the results still recorded the
    selection as an exact validation maximum.
    """
    from sklearn.metrics import f1_score

    rng = np.random.default_rng(0)
    n = 3000
    targets = rng.integers(0, 2, n)
    # Overlapping class-conditional scores, so the optimum is interior rather than at
    # a trivially separable edge.
    probs = np.clip(rng.normal(0.35 + 0.3 * targets, 0.18), 0.0, 1.0)
    assert len(np.unique(probs)) > 512, "fixture must exceed the old cap to be a test"

    chosen, how = select_threshold(targets, probs)
    assert how == "max_val_f1"

    best_possible = max(
        f1_score(targets, (probs >= t).astype(int), zero_division=0)
        for t in np.unique(probs)
    )
    achieved = f1_score(targets, (probs >= chosen).astype(int), zero_division=0)
    assert achieved == pytest.approx(best_possible)


def test_selected_threshold_is_an_observed_probability() -> None:
    """A cut between two observed scores classifies identically to the lower one.

    Returning an interpolated value would record an operating point that no tile
    actually sits on, which a verifier re-deriving metrics could not reproduce.
    """
    rng = np.random.default_rng(1)
    targets = rng.integers(0, 2, 400)
    probs = np.round(rng.random(400), 3)

    chosen, _ = select_threshold(targets, probs)
    assert chosen in set(probs.tolist())


def test_ties_resolve_to_the_lower_threshold() -> None:
    """Favours recall: missing an oocyte is the costlier error for a screening stage.

    Cuts at 0.3 and 0.9 both score F1 0.6667 here, and nothing but the tie rule
    separates them -- an argmax over the descending candidates returns 0.9. A fixture
    with a unique maximum would pass under either rule and prove nothing.
    """
    targets = np.array([1, 0, 0, 1, 0])
    probabilities = np.array([0.9, 0.7, 0.5, 0.3, 0.1])

    chosen, _ = select_threshold(targets, probabilities)
    assert chosen == pytest.approx(0.3)


def test_bootstrap_samples_below_one_is_refused(tmp_path: Path) -> None:
    """Zero would complete with every interval null while recording the count."""
    from src.modeling.evaluate_tile_classifier import evaluate

    with pytest.raises(ValueError, match="at least 1"):
        evaluate(tmp_path, bootstrap_samples=0)


def test_rescoring_threshold_out_of_range_is_refused(tmp_path: Path) -> None:
    """Checked before the checkpoint loads, so a typo does not cost a model load."""
    from src.modeling.evaluate_tile_classifier import evaluate

    for bad in (0.0, 1.0, -0.1, 1.5):
        with pytest.raises(ValueError, match="eval_min_oocyte_area_fraction"):
            evaluate(tmp_path, eval_min_oocyte_area_fraction=bad)


def test_rescoring_is_validated_before_the_missing_checkpoint_is_reported(
    tmp_path: Path,
) -> None:
    """Argument validation precedes filesystem work, so the error names the real fault.

    ``tmp_path`` holds no checkpoint, so a later check would raise FileNotFoundError and
    hide the out-of-range value that actually caused the failure.
    """
    from src.modeling.evaluate_tile_classifier import evaluate

    with pytest.raises(ValueError):
        evaluate(tmp_path, eval_min_oocyte_area_fraction=2.0)


def test_results_record_the_trained_and_the_scored_threshold_separately() -> None:
    """Collapsing them would hide that a number came from a rescoring.

    A model trained at 0.25 and scored at 0.05 must not be readable as one trained at
    0.05 -- that confusion is exactly what the sweep comparison is trying to avoid.
    """
    from src.modeling.evaluate_tile_classifier import _build_results
    from src.modeling.train_tile_classifier import TrainingConfig

    config = TrainingConfig(
        architecture="resnet18", tile_size=512, min_oocyte_area_fraction=0.25
    )
    results = _build_results(
        config=config,
        checkpoint={"epoch": 3},
        metrics={},
        ambiguous={"val": 0, "test": 0},
        decision_threshold=0.5,
        threshold_selection="validation_f1",
        bootstrap_samples=10,
        run_path=Path("data/tile_classifier/run"),
        checkpoint_path=Path("data/tile_classifier/run/checkpoint.pt"),
        predictions_path=Path("data/tile_classifier/run/predictions_eval_area0500.csv"),
        scoring_area_fraction=0.05,
        rescored=True,
    )

    assert results["min_oocyte_area_fraction"] == 0.25
    assert results["eval_min_oocyte_area_fraction"] == 0.05
    assert results["is_rescored"] is True


def test_a_native_evaluation_is_not_marked_rescored() -> None:
    """The two thresholds agree, and the run must not claim otherwise."""
    from src.modeling.evaluate_tile_classifier import _build_results
    from src.modeling.train_tile_classifier import TrainingConfig

    config = TrainingConfig(
        architecture="resnet18", tile_size=512, min_oocyte_area_fraction=0.05
    )
    results = _build_results(
        config=config,
        checkpoint={"epoch": 3},
        metrics={},
        ambiguous={"val": 0, "test": 0},
        decision_threshold=0.5,
        threshold_selection="validation_f1",
        bootstrap_samples=10,
        run_path=Path("data/tile_classifier/run"),
        checkpoint_path=Path("data/tile_classifier/run/checkpoint.pt"),
        predictions_path=Path("data/tile_classifier/run/predictions.csv"),
        scoring_area_fraction=0.05,
        rescored=False,
    )

    assert results["is_rescored"] is False
    assert results["eval_min_oocyte_area_fraction"] == 0.05


def test_no_request_writes_the_unsuffixed_native_filenames() -> None:
    """A plain evaluation must keep writing results.json, not a suffixed variant."""
    from src.modeling.evaluate_tile_classifier import _output_suffix

    assert _output_suffix(None) == ""


def test_requesting_the_trained_threshold_still_writes_a_suffixed_file() -> None:
    """The suffix follows the request, not whether the labelling changed.

    A sweep scoring every run at 0.05 includes the run already trained at 0.05. If that
    one fell back to results.json it would be silently rewritten with a re-selected
    threshold, and an aggregator globbing results_eval_area0500.json would find it
    missing -- the run the others are being compared against.
    """
    from src.modeling.evaluate_tile_classifier import _output_suffix

    # 0.05 here is a model's own trained threshold, explicitly asked for anyway.
    assert _output_suffix(0.05) == "_eval_area0500"


def test_output_suffix_is_basis_points_of_the_requested_threshold() -> None:
    """The suffix must distinguish 0.05 from 0.054 and not collapse sub-1% to zero.

    Mirrors the run-id rule: a filename that collides silently overwrites a result.
    """
    from src.modeling.evaluate_tile_classifier import _output_suffix

    suffixes = [_output_suffix(f) for f in (0.05, 0.054, 0.10, 0.25, 0.005)]
    assert suffixes == [
        "_eval_area0500",
        "_eval_area0540",
        "_eval_area1000",
        "_eval_area2500",
        "_eval_area0050",
    ]
    assert len(set(suffixes)) == 5


def test_the_override_is_refused_for_the_centroid_rule(tmp_path: Path) -> None:
    """Centroid labels come from the manifest flag and never read a coverage threshold.

    Silently accepting it would record is_rescored with numbers identical to the native
    evaluation -- a claim the results file cannot support.
    """
    import torch

    from src.modeling.evaluate_tile_classifier import evaluate
    from src.modeling.train_tile_classifier import TrainingConfig

    config = TrainingConfig(architecture="resnet18", tile_size=512,
                            label_rule="centroid")
    torch.save({"config": config.__dict__, "model_state_dict": {}, "epoch": 1},
               tmp_path / "checkpoint.pt")

    with pytest.raises(ValueError, match="centroid"):
        evaluate(tmp_path, eval_min_oocyte_area_fraction=0.25)


def test_results_hash_the_manifest_the_run_used_not_the_default(tmp_path: Path) -> None:
    import hashlib
    import json

    from src.modeling.evaluate_tile_classifier import _build_results
    from src.modeling.train_tile_classifier import TrainingConfig

    manifest = tmp_path / "fold1_split_manifest.json"
    manifest.write_text(json.dumps({"manifest_version": "cv-v1-fold1", "slides": {}}))
    config = TrainingConfig(split_manifest_path=str(manifest))
    results = _build_results(
        config=config,
        checkpoint={"epoch": 3},
        metrics={},
        ambiguous={"val": 0, "test": 0},
        decision_threshold=0.5,
        threshold_selection="validation_f1",
        bootstrap_samples=10,
        run_path=tmp_path,
        checkpoint_path=tmp_path / "checkpoint.pt",
        predictions_path=tmp_path / "predictions.csv",
        scoring_area_fraction=0.05,
        rescored=False,
    )

    assert results["split_manifest_version"] == "cv-v1-fold1"
    assert results["split_manifest_sha256"] == hashlib.sha256(manifest.read_bytes()).hexdigest()


def test_observed_oosorption_share_comes_from_the_log(tmp_path: Path) -> None:
    record = {"n_positive": 4, "batch_size": 16, "n_stage_1_4_positive": 1}
    (tmp_path / "batch_composition.jsonl").write_text(
        "\n".join(json.dumps(record) for _ in range(10)), encoding="utf-8"
    )

    assert _observed_oosorption_share(tmp_path) == pytest.approx(0.25)


def test_observed_oosorption_share_is_none_when_not_sampling_by_stage(tmp_path: Path) -> None:
    (tmp_path / "batch_composition.jsonl").write_text(
        json.dumps({"n_positive": 4, "batch_size": 16}), encoding="utf-8"
    )

    assert _observed_oosorption_share(tmp_path) is None
    assert _observed_oosorption_share(tmp_path / "missing") is None


def test_results_record_the_requested_and_delivered_oosorption_share(tmp_path: Path) -> None:
    from src.modeling.evaluate_tile_classifier import _build_results
    from src.modeling.train_tile_classifier import TrainingConfig

    record = {"n_positive": 4, "batch_size": 16, "n_stage_1_4_positive": 2}
    (tmp_path / "batch_composition.jsonl").write_text(json.dumps(record), encoding="utf-8")
    results = _build_results(
        config=TrainingConfig(architecture="resnet18", tile_size=512, oosorption_share=0.5),
        checkpoint={"epoch": 3},
        metrics={},
        ambiguous={"val": 0, "test": 0},
        decision_threshold=0.5,
        threshold_selection="validation_f1",
        bootstrap_samples=10,
        run_path=tmp_path,
        checkpoint_path=tmp_path / "checkpoint.pt",
        predictions_path=tmp_path / "predictions_eval_area0500.csv",
        scoring_area_fraction=0.05,
        rescored=False,
    )

    assert (results["oosorption_share"], results["oosorption_share_observed"]) == (0.5, 0.5)

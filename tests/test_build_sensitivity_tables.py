"""The command that rebuilds the sensitivity tables from CV results on disk."""

from __future__ import annotations

import functools
import json
import operator
import statistics
import sys
from pathlib import Path

import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import build_sensitivity_tables as cli

CONFIG = {
    "architecture": "resnet18", "encoder_name": None, "tile_size": 512, "label_rule": "area",
    "min_oocyte_area_fraction": 0.05, "epochs": 30, "patience": 5, "batch_size": 64,
    "lr": 1e-4, "weight_decay": 1e-4, "positive_fraction": 0.25, "hard_negative_mining": False,
    "warmup_epochs": 0, "hard_negative_pool_fraction": 0.0, "hard_negative_share": 0.0,
    "head_hidden_dim": 512, "head_dropout": 0.25, "seed": 42, "num_workers": 7,
    "quadrant_pooling": "mean", "output_dir": "data/tile_classifier_cv/runs",
    "max_train_slides": None, "max_batches_per_epoch": None, "max_val_tiles": None,
}


def _write_run(cv_dir: Path, cv_run_id: str, auprcs, *, is_partial=False, **overrides):
    results = {
        "cv_run_id": cv_run_id,
        "config": {**CONFIG, **overrides},
        "augmentation": "standard",
        "fold_manifest_sha256": "f" * 64,
        "is_partial": is_partial,
        "is_subset_run": False,
        "per_fold": [{"fold": i, "auprc": a, "auprc_lift": a / 0.1, "best_epoch": 3}
                     for i, a in enumerate(auprcs, start=1)],
        "summary": {"auprc": {"mean": statistics.mean(auprcs)},
                    "auprc_lift": {"mean": statistics.mean(a / 0.1 for a in auprcs)}},
    }
    (cv_dir / cv_run_id).mkdir(parents=True)
    (cv_dir / cv_run_id / "cv_results.json").write_text(json.dumps(results), encoding="utf-8")


@pytest.fixture
def cv_dir(tmp_path):
    cv_dir = tmp_path / "cv"
    _write_run(cv_dir, "ref", [0.80, 0.90])
    _write_run(cv_dir, "s43", [0.81, 0.90], seed=43)
    _write_run(cv_dir, "lr", [0.70, 0.90], lr=1e-3)
    _write_run(cv_dir, "two", [0.70, 0.90], lr=1e-3, batch_size=32)
    _write_run(cv_dir, "smoke", [0.70, 0.90], lr=1e-3, is_partial=True)
    (cv_dir / "runs" / "x").mkdir(parents=True)
    return cv_dir


def _read(out_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(out_dir / f"{name}.tsv", sep="\t")


def test_writes_the_three_tables(cv_dir, tmp_path, capsys):
    out_dir = tmp_path / "out"
    assert cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)]) == 0

    floors = _read(out_dir, "noise_floors")
    assert floors[["study", "reference_cv_run_id"]].shape == (1, 2)
    assert floors.loc[0, "reference_cv_run_id"] == "ref"
    assert json.loads(floors.loc[0, "seeds"]) == [42, 43]
    assert floors.loc[0, "noise"] == pytest.approx(0.05)

    rows = _read(out_dir, "sensitivity_rows")
    assert list(rows["cv_run_id"]) == ["lr"]
    assert rows.loc[0, "parameter"] == "lr"
    assert rows.loc[0, "verdict"] == "sensitive"
    assert json.loads(rows.loc[0, "fold_auprc_deltas"]) == pytest.approx([-0.1, 0.0])
    assert rows.loc[0, "architecture"] == "resnet18"

    skipped = _read(out_dir, "skipped_runs").set_index("cv_run_id")
    assert skipped.loc["two", "reason"] == "changes lr, batch_size"
    assert skipped.loc["smoke", "reason"] == "partial or subset run"
    assert pd.isna(skipped.loc["smoke", "study"])

    printed = capsys.readouterr().out
    assert "5 CV results, 1 studies, 1 sensitivity rows, 2 runs left out" in printed
    assert "sensitive 1" in printed


def test_refuses_to_replace_tables_without_overwrite(cv_dir, tmp_path):
    out_dir = tmp_path / "out"
    args = ["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)]
    cli.main(args)
    _write_run(cv_dir, "bs", [0.80, 0.91], batch_size=32)
    with pytest.raises(FileExistsError):
        cli.main(args)
    assert len(_read(out_dir, "sensitivity_rows")) == 1
    cli.main([*args, "--overwrite"])
    assert len(_read(out_dir, "sensitivity_rows")) == 2


def test_an_empty_cv_directory_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="no cv_results.json"):
        cli.main(["--cv-dir", str(tmp_path), "--output-dir", str(tmp_path / "out")])


def test_tables_without_rows_keep_their_header(tmp_path):
    cv_dir = tmp_path / "cv"
    _write_run(cv_dir, "ref", [0.80, 0.90])
    _write_run(cv_dir, "s43", [0.81, 0.90], seed=43)
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    rows = _read(out_dir, "sensitivity_rows")
    assert rows.empty
    assert {"study", "architecture", "parameter", "verdict", "adopted"} <= set(rows.columns)
    assert _read(out_dir, "skipped_runs").empty


def test_row_columns_match_the_rows_the_analysis_builds(cv_dir):
    results, _ = cli.load_cv_results(cv_dir)
    [study] = cli.analyse(results)["studies"]
    assert tuple(study["rows"][0]) == cli.ROW_FIELDS


@pytest.mark.parametrize("target", ["cv", "."])
def test_refuses_an_output_directory_holding_the_cv_results(cv_dir, target):
    out_dir = cv_dir if target == "cv" else cv_dir.parent
    with pytest.raises(SystemExit, match="holds the CV results"):
        cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir), "--overwrite"])
    assert (cv_dir / "ref" / "cv_results.json").exists()


def test_an_unreadable_result_is_left_out_with_its_path(cv_dir, tmp_path):
    (cv_dir / "broken").mkdir()
    (cv_dir / "broken" / "cv_results.json").write_text('{"cv_run_id": "bro', encoding="utf-8")
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    skipped = _read(out_dir, "skipped_runs").set_index("cv_run_id")
    assert skipped.loc["broken", "reason"].startswith("unreadable ")
    assert str(cv_dir / "broken" / "cv_results.json") in skipped.loc["broken", "reason"]
    assert len(_read(out_dir, "sensitivity_rows")) == 1


def test_a_copied_run_directory_is_left_out(cv_dir, tmp_path):
    results = (cv_dir / "ref" / "cv_results.json").read_text(encoding="utf-8")
    (cv_dir / "ref.bak").mkdir()
    (cv_dir / "ref.bak" / "cv_results.json").write_text(results, encoding="utf-8")
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    skipped = _read(out_dir, "skipped_runs").set_index("cv_run_id")
    assert skipped.loc["ref.bak", "reason"] == "directory name differs from cv_run_id ref"
    assert _read(out_dir, "noise_floors").loc[0, "reference_cv_run_id"] == "ref"


def test_the_tables_written_are_the_ones_the_guard_allows(cv_dir, tmp_path):
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    assert sorted(p.name for p in out_dir.iterdir()) == sorted(f"{t}.tsv" for t in cli.TABLES)
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir), "--overwrite"])


@pytest.mark.parametrize("inside", ["runs", "ref"])
def test_overwrite_refuses_a_directory_holding_anything_else(cv_dir, inside):
    target = cv_dir / inside
    (target / "keep.txt").write_text("x", encoding="utf-8")
    before = sorted(p.name for p in target.iterdir())
    with pytest.raises(SystemExit, match="holds more than sensitivity tables"):
        cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(target), "--overwrite"])
    assert sorted(p.name for p in target.iterdir()) == before


def test_overwrite_refuses_a_previous_directory_holding_anything_else(cv_dir, tmp_path):
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    previous = tmp_path / "out.previous"
    previous.mkdir()
    (previous / "cv_results.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="out.previous holds more"):
        cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir), "--overwrite"])
    assert (previous / "cv_results.json").exists()


def test_a_result_missing_a_field_the_analysis_reads_is_left_out(cv_dir, tmp_path):
    (cv_dir / "bare").mkdir()
    (cv_dir / "bare" / "cv_results.json").write_text(
        json.dumps({"cv_run_id": "bare", "per_fold": []}), encoding="utf-8")
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    skipped = _read(out_dir, "skipped_runs").set_index("cv_run_id")
    assert "KeyError('config')" in skipped.loc["bare", "reason"]


def test_overwrite_refuses_a_directory_named_like_a_table(cv_dir, tmp_path):
    out_dir = tmp_path / "out"
    (out_dir / "noise_floors.tsv").mkdir(parents=True)
    (out_dir / "noise_floors.tsv" / "keep.txt").write_text("x", encoding="utf-8")
    with pytest.raises(SystemExit, match="holds more than sensitivity tables"):
        cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir), "--overwrite"])
    assert (out_dir / "noise_floors.tsv" / "keep.txt").exists()


@pytest.mark.parametrize("path, value", [
    (("per_fold", 0, "auprc"), "0.8"),
    (("per_fold", 0, "fold"), [1]),
    (("summary", "auprc_lift", "mean"), "8.5"),
    (("config", "architecture"), None),
    (("config", "seed"), "42"),
    (("config", "lr"), "1e-3"),
    (("config", "hard_negative_mining"), 1),
    (("config", "batch_size"), 64.0),
    (("config", "oosorption_share"), "0.25"),
])
def test_a_mistyped_field_is_left_out_not_fatal(cv_dir, tmp_path, path, value):
    target = cv_dir / "lr" / "cv_results.json"
    run = json.loads(target.read_text(encoding="utf-8"))
    functools.reduce(operator.getitem, path[:-1], run)[path[-1]] = value
    target.write_text(json.dumps(run), encoding="utf-8")
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    skipped = _read(out_dir, "skipped_runs").set_index("cv_run_id")
    assert "TypeError" in skipped.loc["lr", "reason"]


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_a_non_finite_number_is_left_out(cv_dir, tmp_path, value):
    target = cv_dir / "lr" / "cv_results.json"
    run = json.loads(target.read_text(encoding="utf-8"))
    run["summary"]["auprc_lift"]["mean"] = value
    target.write_text(json.dumps(run), encoding="utf-8")
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    skipped = _read(out_dir, "skipped_runs").set_index("cv_run_id")
    assert "ValueError" in skipped.loc["lr", "reason"]
    assert _read(out_dir, "sensitivity_rows").empty


def test_a_huge_integer_is_left_out(cv_dir, tmp_path):
    target = cv_dir / "lr" / "cv_results.json"
    text = target.read_text(encoding="utf-8").replace('"auprc": 0.7,', '"auprc": 1' + "0" * 400 + ",")
    assert "0" * 400 in text
    target.write_text(text, encoding="utf-8")
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    skipped = _read(out_dir, "skipped_runs").set_index("cv_run_id")
    assert "OverflowError" in skipped.loc["lr", "reason"]


def test_a_non_finite_swept_setting_is_left_out(cv_dir, tmp_path):
    target = cv_dir / "lr" / "cv_results.json"
    run = json.loads(target.read_text(encoding="utf-8"))
    run["config"]["head_dropout"] = float("nan")
    target.write_text(json.dumps(run), encoding="utf-8")
    out_dir = tmp_path / "out"
    cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)])
    skipped = _read(out_dir, "skipped_runs").set_index("cv_run_id")
    assert "config.head_dropout" in skipped.loc["lr", "reason"]


def test_only_unreadable_results_still_publish_the_reasons(tmp_path):
    cv_dir = tmp_path / "cv"
    (cv_dir / "broken").mkdir(parents=True)
    (cv_dir / "broken" / "cv_results.json").write_text("{", encoding="utf-8")
    out_dir = tmp_path / "out"
    assert cli.main(["--cv-dir", str(cv_dir), "--output-dir", str(out_dir)]) == 0
    skipped = _read(out_dir, "skipped_runs").set_index("cv_run_id")
    assert skipped.loc["broken", "reason"].startswith("unreadable ")
    assert _read(out_dir, "noise_floors").empty
    assert _read(out_dir, "sensitivity_rows").empty

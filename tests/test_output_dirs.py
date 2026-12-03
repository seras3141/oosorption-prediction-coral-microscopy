"""Publishing an output directory: stale files and links at the output and backup paths."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import src.modeling.output_dirs as output_dirs


@pytest.mark.parametrize("stale_at", ["out_dir", "previous"])
def test_overwrite_replaces_a_stale_file_left_at_the_output_path(tmp_path: Path, stale_at) -> None:
    out_dir = tmp_path / "cv1"
    previous = tmp_path / "cv1.previous"
    if stale_at == "out_dir":
        out_dir.write_text("stale", encoding="utf-8")
    else:
        out_dir.mkdir()
        previous.write_text("stale", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "predictions.csv").write_text("new", encoding="utf-8")

    output_dirs.swap_into_place(staging, out_dir)

    assert (out_dir / "predictions.csv").read_text(encoding="utf-8") == "new"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cv1"]


def test_overwrite_refuses_a_symbolic_link_at_the_output_path(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep.csv").write_text("old", encoding="utf-8")
    out_dir = tmp_path / "cv1"
    out_dir.symlink_to(target)
    staging = tmp_path / "staging"
    staging.mkdir()

    with pytest.raises(FileExistsError, match="symbolic link"):
        output_dirs.swap_into_place(staging, out_dir)
    assert (target / "keep.csv").read_text(encoding="utf-8") == "old"


def test_a_stale_backup_link_is_removed_without_touching_its_target(tmp_path: Path) -> None:
    target = tmp_path / "elsewhere"
    target.mkdir()
    (target / "keep.csv").write_text("old", encoding="utf-8")
    (tmp_path / "cv1.previous").symlink_to(target)
    staging = tmp_path / "staging"
    staging.mkdir()

    output_dirs.swap_into_place(staging, tmp_path / "cv1")

    assert (target / "keep.csv").read_text(encoding="utf-8") == "old"
    assert sorted(path.name for path in tmp_path.iterdir()) == ["cv1", "elsewhere"]


def test_a_failed_move_does_not_restore_a_stale_backup(tmp_path: Path, monkeypatch) -> None:
    previous = tmp_path / "cv1.previous"
    previous.mkdir()
    (previous / "predictions.csv").write_text("stale", encoding="utf-8")
    staging = tmp_path / "staging"
    staging.mkdir()
    real_replace = output_dirs.os.replace

    def replace(source, destination):
        if Path(source) == staging:
            raise OSError("quota")
        real_replace(source, destination)

    monkeypatch.setattr(output_dirs.os, "replace", replace)

    with pytest.raises(OSError, match="quota"):
        output_dirs.swap_into_place(staging, tmp_path / "cv1")
    assert not (tmp_path / "cv1").exists()
    assert (previous / "predictions.csv").read_text(encoding="utf-8") == "stale"

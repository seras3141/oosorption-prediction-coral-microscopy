"""The annotation QC table, its flags and the report script, on a hand-built slide directory."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts import annotation_qc_report
from src.qc import annotation_qc, annotation_report
from src.qc.annotation_report import COLUMNS, FLAGS, add_flags, annotation_table, summarise

SLIDE = "S_A_1_1-2"
CUT0, CUT1 = f"{SLIDE}_cut000", f"{SLIDE}_cut001"
CUT_PX = 400
MPP = 0.5
STAINED = (150, 60, 120)
GLASS = (235, 235, 235)


def _square(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def _feature(coordinates: list[list[float]], name: str = "Oosorption Stage 0",
             feature_id: str = "f") -> dict:
    return {"type": "Feature", "id": feature_id, "properties": {"name": name},
            "geometry": {"type": "LineString", "coordinates": coordinates}}


SCRIBBLE = [[(-1) ** i * 10 + 100 + i, (-1) ** (i // 2) * 10 + 250] for i in range(48)]
CUT0_FEATURES = [
    _feature(_square(0, 0, 150, 150), feature_id="tissue"),
    _feature(_square(140, 0, 200, 150), name="Oosorption Stage 3", feature_id="neighbour"),
    _feature(_square(250, 0, 400, 150), feature_id="glass"),
    _feature(SCRIBBLE, feature_id="scribble"),
    _feature(_square(0, 300, 40, 340), name="oosorption stage 2", feature_id="typo"),
]


def _write_slide(root: Path, size: tuple[int, int] = (CUT_PX // 8, CUT_PX // 8)) -> Path:
    slide_dir = root / SLIDE
    slide_dir.mkdir(parents=True)
    cuts = [{"index": index, "name": name, "level0_size": [CUT_PX, CUT_PX],
             "preview_path": f"{name}_preview.png"} for index, name in enumerate((CUT0, CUT1))]
    (slide_dir / f"{SLIDE}_cuts.json").write_text(
        json.dumps({"mpp_x": MPP, "mpp_y": MPP, "cuts": cuts}), encoding="utf-8")
    for name, features in ((CUT0, CUT0_FEATURES), (CUT1, [])):
        (slide_dir / f"{name}_annotations.geojson").write_text(
            json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")
        preview = np.full((size[1], size[0], 3), GLASS, dtype=np.uint8)
        preview[:, : size[0] // 2] = STAINED
        Image.fromarray(preview).save(slide_dir / f"{name}_preview.png")
    (slide_dir / f"{SLIDE}_remap_report.json").write_text(
        json.dumps({"stem": SLIDE, "unassigned_ids": ["outside"]}), encoding="utf-8")
    return slide_dir


@pytest.fixture
def table(tmp_path: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    _write_slide(tmp_path)
    return annotation_table(tmp_path, excluded_cuts=frozenset({CUT0}))


def _row(annotations: pd.DataFrame, feature_id: str) -> pd.Series:
    return annotations.set_index("feature_id").loc[feature_id]


def test_one_row_per_annotation_and_per_unassigned_id(table) -> None:
    annotations, _ = table

    assert list(annotations.columns) == [*COLUMNS, *FLAGS]
    assert annotations["feature_id"].tolist() == [
        "tissue", "neighbour", "glass", "scribble", "typo", "outside"]
    assert annotations["feature"].tolist()[:5] == [0, 1, 2, 3, 4]
    assert annotations["feature"].isna().tolist() == [False] * 5 + [True]


def test_the_unassigned_row_carries_only_its_flag(table) -> None:
    outside = _row(table[0], "outside")

    assert [flag for flag in FLAGS if outside[flag]] == ["unassigned"]
    assert outside["slide"] == SLIDE
    assert pd.isna(outside["cut"])


def test_flags_on_the_hand_built_cut(table) -> None:
    annotations, _ = table
    flagged = {feature_id: [flag for flag in FLAGS if _row(annotations, feature_id)[flag]]
               for feature_id in annotations["feature_id"]}

    assert flagged["tissue"] == ["overlap"]
    assert flagged["neighbour"] == ["overlap"]
    assert flagged["glass"] == ["off_tissue"]
    assert flagged["scribble"] == ["slip", "broken_outline", "small", "stage0_irregular"]
    assert flagged["typo"] == ["small", "bad_stage"]


def test_overlap_names_the_partner_and_lists_the_pair(table) -> None:
    annotations, overlaps = table

    assert _row(annotations, "tissue")["overlap_with"] == 1
    assert _row(annotations, "neighbour")["overlap_with"] == 0
    assert _row(annotations, "neighbour")["overlap_share"] == pytest.approx(10 / 60)
    assert _row(annotations, "glass")["overlap_share"] == 0.0
    assert overlaps.to_dict("records") == [
        {"slide": SLIDE, "cut": CUT0, "cut_excluded": True, "first": 0, "second": 1,
         "share": pytest.approx(10 / 60)}]


def test_an_unmeasured_annotation_has_no_overlap_share(tmp_path: Path) -> None:
    slide_dir = _write_slide(tmp_path)
    (slide_dir / f"{CUT1}_annotations.geojson").write_text(json.dumps(
        {"type": "FeatureCollection",
         "features": [_feature([[10, 10], [20, 20]], feature_id="line"),
                      _feature(_square(0, 0, 150, 150), feature_id="alone")]}),
        encoding="utf-8")

    annotations, _ = annotation_table(tmp_path)

    assert math.isnan(_row(annotations, "line")["overlap_share"])
    assert _row(annotations, "alone")["overlap_share"] == 0.0


def test_tissue_share_reads_the_cut_preview(table) -> None:
    annotations, _ = table

    assert _row(annotations, "tissue")["tissue_share"] == 1.0
    assert _row(annotations, "glass")["tissue_share"] == 0.0


def test_an_excluded_cut_is_reported_and_marked(table) -> None:
    annotations, _ = table

    assert annotations["cut_excluded"].tolist()[:5] == [True] * 5


def test_a_preview_scaled_differently_on_each_axis_is_refused(tmp_path: Path) -> None:
    _write_slide(tmp_path, size=(CUT_PX // 8, CUT_PX // 4))

    with pytest.raises(ValueError, match="scaled differently"):
        annotation_table(tmp_path)


@pytest.mark.parametrize("mpp", [None, 0, "0.5", math.inf, True])
def test_a_slide_without_a_usable_pixel_size_is_refused(tmp_path: Path, mpp) -> None:
    manifest = _write_slide(tmp_path) / f"{SLIDE}_cuts.json"
    cuts = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps(cuts | {"mpp_y": mpp}), encoding="utf-8")

    with pytest.raises(ValueError, match="mpp_x and mpp_y must be positive numbers"):
        annotation_table(tmp_path)


def test_a_cut_without_a_preview_is_refused(tmp_path: Path) -> None:
    manifest = _write_slide(tmp_path) / f"{SLIDE}_cuts.json"
    cuts = json.loads(manifest.read_text(encoding="utf-8"))
    del cuts["cuts"][1]["preview_path"]
    manifest.write_text(json.dumps(cuts), encoding="utf-8")

    with pytest.raises(ValueError, match=f"cut {CUT1} has no preview_path"):
        annotation_table(tmp_path)


@pytest.mark.parametrize("size", [[0, CUT_PX], [CUT_PX], None, [True, CUT_PX]])
def test_a_cut_without_a_usable_size_is_refused(tmp_path: Path, size) -> None:
    manifest = _write_slide(tmp_path) / f"{SLIDE}_cuts.json"
    cuts = json.loads(manifest.read_text(encoding="utf-8"))
    cuts["cuts"][1]["level0_size"] = size
    manifest.write_text(json.dumps(cuts), encoding="utf-8")

    with pytest.raises(ValueError, match=f"cut {CUT1} has level0_size"):
        annotation_table(tmp_path)


@pytest.mark.parametrize("name, content, message", [
    (f"{CUT1}_annotations.geojson", [], "does not hold a JSON object"),
    (f"{CUT1}_annotations.geojson", {"type": "FeatureCollection"}, "features must be a list"),
    (f"{CUT1}_annotations.geojson", {"features": {"a": {}}}, "features must be a list"),
    (f"{SLIDE}_remap_report.json", {"stem": SLIDE, "n_unassigned": 3},
     "unassigned_ids must be a list"),
])
def test_input_files_of_the_wrong_shape_are_refused(tmp_path: Path, name, content,
                                                    message) -> None:
    slide_dir = _write_slide(tmp_path)
    (slide_dir / name).write_text(json.dumps(content), encoding="utf-8")

    with pytest.raises(ValueError, match=f"{name}.*{message}"):
        annotation_table(tmp_path)


@pytest.mark.parametrize("content", [b'{"features": [', b"\xff\xfe"])
def test_an_unreadable_input_file_is_named(tmp_path: Path, content: bytes) -> None:
    slide_dir = _write_slide(tmp_path)
    (slide_dir / f"{SLIDE}_remap_report.json").write_bytes(content)

    with pytest.raises(ValueError, match=f"{SLIDE}_remap_report.json is not readable JSON"):
        annotation_table(tmp_path)


def test_a_missing_preview_file_is_refused(tmp_path: Path) -> None:
    slide_dir = _write_slide(tmp_path)
    (slide_dir / f"{CUT1}_preview.png").unlink()

    with pytest.raises(ValueError, match=f"{CUT1}_preview.png is missing"):
        annotation_table(tmp_path)


def _write_cut1(slide_dir: Path, features: list[dict]) -> None:
    (slide_dir / f"{CUT1}_annotations.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": features}), encoding="utf-8")


def test_annotations_that_could_not_be_measured_are_flagged(tmp_path: Path) -> None:
    slide_dir = _write_slide(tmp_path)
    _write_cut1(slide_dir, [
        {"type": "Feature", "id": "no_geometry", "geometry": None,
         "properties": {"name": "Oosorption Stage 1"}},
        _feature(_square(1000, 1000, 1100, 1100), feature_id="outside_cut")])

    annotations, _ = annotation_table(tmp_path)

    for feature_id in ("no_geometry", "outside_cut"):
        assert _row(annotations, feature_id)["unmeasured"]
    assert not annotations.set_index("feature_id").loc[
        ["tissue", "neighbour", "glass", "scribble", "typo", "outside"], "unmeasured"].any()


def test_an_overlap_that_could_not_be_computed_keeps_the_measured_ones(tmp_path: Path,
                                                                       monkeypatch) -> None:
    slide_dir = _write_slide(tmp_path)
    c_bounds = (0.0, 50.0, 100.0, 150.0)
    _write_cut1(slide_dir, [_feature(_square(0, 0, 100, 100), feature_id="a"),
                            _feature(_square(50, 0, 150, 100), feature_id="b"),
                            _feature(_square(*c_bounds), feature_id="c")])
    exact = annotation_qc.intersection

    def fail_on_c(first, second, **kwargs):
        if c_bounds in (first.bounds, second.bounds):
            raise annotation_qc.ShapelyError("TopologyException")
        return exact(first, second, **kwargs)

    monkeypatch.setattr(annotation_qc, "intersection", fail_on_c)
    annotations, overlaps = annotation_table(tmp_path)

    a, c = _row(annotations, "a"), _row(annotations, "c")
    assert a["overlap_share"] == pytest.approx(0.5)
    assert a["overlap_with"] == 1
    assert (a["overlap"], a["unmeasured"], a["overlaps_not_computed"]) == (True, True, 1)
    assert math.isnan(c["overlap_share"])
    assert (c["unmeasured"], c["overlaps_not_computed"]) == (True, 2)
    summary = summarise(annotations, overlaps)
    assert (summary["overlap_pairs"], summary["overlap_pairs_not_computed"]) == (2, 2)


def test_a_missing_cuts_root_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="is not a directory"):
        annotation_table(tmp_path / "missing")


def test_a_dangling_link_as_the_output_is_refused(tmp_path: Path) -> None:
    _write_slide(tmp_path / "cuts")
    (tmp_path / "report").symlink_to(tmp_path / "elsewhere")

    with pytest.raises(SystemExit, match="already exists"):
        annotation_qc_report.main(["--cuts-root", str(tmp_path / "cuts"),
                                   "--out", str(tmp_path / "report")])

    assert not (tmp_path / "elsewhere").exists()


def test_a_directory_without_its_manifest_is_skipped_with_a_warning(tmp_path: Path,
                                                                    caplog) -> None:
    _write_slide(tmp_path)
    (tmp_path / "S_B_1_1-2").mkdir()

    annotations, _ = annotation_table(tmp_path)

    assert annotations["slide"].unique().tolist() == [SLIDE]
    assert "S_B_1_1-2 has no S_B_1_1-2_cuts.json; skipped" in caplog.text


def test_a_slide_with_only_unassigned_ids_has_no_annotations(tmp_path: Path) -> None:
    slide_dir = _write_slide(tmp_path)
    (slide_dir / f"{CUT0}_annotations.geojson").write_text(
        json.dumps({"type": "FeatureCollection", "features": []}), encoding="utf-8")

    summary = summarise(*annotation_table(tmp_path))

    assert summary["slides_with_annotations"] == 0
    assert summary["unassigned"] == 1


@pytest.mark.parametrize("level0_size, preview_size, fits", [
    ([64000, 800], (1000, 12), True),
    ([64000, 100], (1000, 1), True),
    ([64000, 100], (1000, 2), False),
    ([400, 400], (50, 100), False),
    ([10, 400], (1, 50), True),
])
def test_both_preview_sides_must_come_from_one_downsample(level0_size, preview_size,
                                                         fits) -> None:
    assert annotation_report._one_downsample_fits(level0_size, preview_size) is fits


@pytest.mark.parametrize("cuts", [None, {"name": CUT0}, [{"index": 0}], ["cut"]])
def test_a_manifest_without_named_cuts_is_refused(tmp_path: Path, cuts) -> None:
    manifest = _write_slide(tmp_path) / f"{SLIDE}_cuts.json"
    content = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps(content | {"cuts": cuts}), encoding="utf-8")

    with pytest.raises(ValueError, match="cuts must be a list of entries with a name"):
        annotation_table(tmp_path)


def test_an_excluded_cut_its_slide_lacks_is_warned_about(tmp_path: Path, caplog) -> None:
    _write_slide(tmp_path)

    annotation_table(tmp_path, excluded_cuts=frozenset(
        {CUT0, f"{SLIDE}_cut009", "S_B_1_1-2_cut000"}))

    assert f"{SLIDE}_cut009 is listed as excluded but its slide has no such cut" in caplog.text
    assert CUT0 not in caplog.text
    assert "S_B_1_1-2_cut000" not in caplog.text


def test_a_narrow_preview_may_lose_a_pixel_to_truncation(tmp_path: Path) -> None:
    preview = tmp_path / "narrow.png"
    Image.fromarray(np.full((12, 1000, 3), STAINED, dtype=np.uint8)).save(preview)

    tissue, scale_x, scale_y = annotation_report._preview_tissue(preview, [64000, 800])

    assert tissue.shape == (12, 1000)
    assert (scale_x, scale_y) == (1000 / 64000, 12 / 800)


def test_a_missing_cut_file_is_refused(tmp_path: Path) -> None:
    slide_dir = _write_slide(tmp_path)
    (slide_dir / f"{CUT1}_annotations.geojson").unlink()

    with pytest.raises(ValueError, match=f"{CUT1}_annotations.geojson is missing"):
        annotation_table(tmp_path)


def test_a_root_without_slides_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="has no <slide>/<slide>_cuts.json"):
        annotation_table(tmp_path)


def test_a_directory_holding_another_slides_manifest_is_not_read(tmp_path: Path) -> None:
    slide_dir = _write_slide(tmp_path)
    copy = tmp_path / f"{SLIDE}_old"
    copy.mkdir()
    for path in slide_dir.iterdir():
        (copy / path.name).write_bytes(path.read_bytes())

    annotations, _ = annotation_table(tmp_path)

    assert annotations["slide"].unique().tolist() == [SLIDE]
    assert len(annotations) == 6


def _flag_row(**values) -> dict:
    return {"assigned": True, "standard_name": True, "repair": "kept", "stage": 0,
            "trace_ratio": 1.0, "overlap_share": 0.0, "equivalent_diameter_um": 100.0,
            "solidity": 1.0, "tissue_share": 1.0, "overlaps_not_computed": 0, **values}


@pytest.mark.parametrize("values, flag, raised", [
    ({"trace_ratio": 4.0}, "slip", False),
    ({"trace_ratio": 4.0001}, "slip", True),
    ({"trace_ratio": 4.0}, "slip_review", True),
    ({"trace_ratio": 4.0001}, "slip_review", False),
    ({"trace_ratio": 2.0}, "slip_review", True),
    ({"trace_ratio": 1.9999}, "slip_review", False),
    ({"repair": "dropped"}, "broken_outline", True),
    ({"repair": "skipped"}, "broken_outline", False),
    ({"repair": "skipped"}, "unmeasured", True),
    ({"repair": "dropped"}, "unmeasured", False),
    ({"overlap_share": math.nan}, "unmeasured", True),
    ({"tissue_share": math.nan}, "unmeasured", True),
    ({"equivalent_diameter_um": math.nan}, "unmeasured", True),
    ({"overlaps_not_computed": 1}, "unmeasured", True),
    ({"assigned": False, "repair": None, "tissue_share": math.nan}, "unmeasured", False),
    ({"overlap_share": 0.05}, "overlap", False),
    ({"overlap_share": 0.0501}, "overlap", True),
    ({"equivalent_diameter_um": 49.99}, "small", True),
    ({"equivalent_diameter_um": 50.0}, "small", False),
    ({"equivalent_diameter_um": 500.0}, "large", True),
    ({"equivalent_diameter_um": 499.99}, "large", False),
    ({"solidity": 0.79}, "stage0_irregular", True),
    ({"solidity": 0.8}, "stage0_irregular", False),
    ({"solidity": 0.5, "stage": 3}, "stage0_irregular", False),
    ({"tissue_share": 0.49}, "off_tissue", True),
    ({"tissue_share": 0.5}, "off_tissue", False),
    ({"standard_name": False}, "bad_stage", True),
    ({"assigned": False, "standard_name": None}, "bad_stage", False),
    ({"assigned": False}, "unassigned", True),
])
def test_flag_thresholds(values: dict, flag: str, raised: bool) -> None:
    table = pd.DataFrame([_flag_row(**values)]).astype({"stage": "Int64"})

    assert bool(add_flags(table)[flag].iloc[0]) is raised


def test_an_unmeasured_annotation_raises_only_the_unmeasured_flag() -> None:
    unmeasured = _flag_row(trace_ratio=math.nan, overlap_share=math.nan, solidity=math.nan,
                           equivalent_diameter_um=math.nan, tissue_share=math.nan,
                           repair="skipped")

    flags = add_flags(pd.DataFrame([unmeasured]).astype({"stage": "Int64"}))

    assert [flag for flag in FLAGS if flags[flag].iloc[0]] == ["unmeasured"]


def test_summary_counts(table) -> None:
    summary = summarise(*table)

    assert summary["annotations"] == 5
    assert summary["unassigned"] == 1
    assert summary["slides_with_annotations"] == 1
    assert summary["cuts_with_annotations"] == 1
    assert summary["excluded_cuts_with_annotations"] == 1
    assert summary["flags_in_excluded_cuts"] == summary["flags"] | {"unassigned": 0}
    assert summary["flags"]["small"] == 2
    assert summary["flags"]["unassigned"] == 1
    assert summary["stages"] == {"0": 3, "3": 1, "2": 1}
    assert summary["repair"] == {"kept": 4, "dropped": 1}
    assert summary["overlap_pairs"] == 1
    assert summary["overlap_pairs_above_threshold"] == 1


def test_summary_counts_only_pairs_above_the_overlap_threshold(table) -> None:
    annotations, overlaps = table
    slight = pd.DataFrame([{"slide": SLIDE, "cut": CUT0, "first": 2, "second": 4,
                            "share": 0.05}])

    summary = summarise(annotations, pd.concat([overlaps, slight], ignore_index=True))

    assert summary["overlap_pairs"] == 2
    assert summary["overlap_pairs_above_threshold"] == 1


def test_the_script_writes_the_report_and_refuses_to_overwrite_it(tmp_path: Path) -> None:
    _write_slide(tmp_path / "cuts")
    out = tmp_path / "report"
    args = ["--cuts-root", str(tmp_path / "cuts"), "--out", str(out)]

    assert annotation_qc_report.main(args) == 0

    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["annotations"] == 5
    assert summary["inputs"]["cuts_root"] == str(tmp_path / "cuts")
    assert summary["git_dirty"] in (True, False)
    assert summary["inputs"]["cut_exclusions_sha256"]
    assert len(pd.read_csv(out / "annotations.csv")) == 6
    assert len(pd.read_csv(out / "overlaps.csv")) == 1
    with pytest.raises(SystemExit, match="already exists; choose another --out"):
        annotation_qc_report.main(args)


def test_the_summary_counts_no_excluded_cut_when_none_is_excluded(tmp_path: Path) -> None:
    _write_slide(tmp_path)

    assert summarise(*annotation_table(tmp_path))["excluded_cuts_with_annotations"] == 0


def test_the_report_directory_is_readable_by_the_group(tmp_path: Path) -> None:
    _write_slide(tmp_path / "cuts")
    out = tmp_path / "report"
    previous = os.umask(0o022)
    try:
        annotation_qc_report.main(["--cuts-root", str(tmp_path / "cuts"), "--out", str(out)])
    finally:
        os.umask(previous)

    assert out.stat().st_mode & 0o050 == 0o050


def test_a_failed_write_leaves_no_partial_report(tmp_path: Path, monkeypatch) -> None:
    _write_slide(tmp_path / "cuts")
    out = tmp_path / "report"

    monkeypatch.setattr(annotation_qc_report, "summarise",
                        lambda *tables: {"unwritable": object()})
    with pytest.raises(TypeError, match="not JSON serializable"):
        annotation_qc_report.main(["--cuts-root", str(tmp_path / "cuts"), "--out", str(out)])

    assert sorted(path.name for path in tmp_path.iterdir()) == ["cuts"]


def test_relative_paths_are_read_from_the_repository_root(tmp_path: Path, monkeypatch) -> None:
    _write_slide(tmp_path / "cuts")
    monkeypatch.chdir(tmp_path / "cuts")
    relative = Path(os.path.relpath(tmp_path, REPO_ROOT))

    annotation_qc_report.main(["--cuts-root", str(relative / "cuts"),
                               "--out", str(relative / "report")])

    summary = json.loads((tmp_path / "report" / "summary.json").read_text(encoding="utf-8"))
    assert summary["inputs"]["cuts_root"] == str(tmp_path / "cuts")
    assert summary["inputs"]["cut_exclusions"] == str(REPO_ROOT / "configs/cut_exclusions.csv")


@pytest.mark.parametrize("status, dirty", [(" M src/x.py", True), ("", False), (None, None)])
def test_the_summary_says_whether_the_working_tree_was_dirty(status, dirty, monkeypatch) -> None:
    monkeypatch.setattr(annotation_qc_report, "_git", lambda *command: status)

    assert annotation_qc_report._git_dirty() is dirty

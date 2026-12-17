"""The annotation QC table: one row per annotation of every cut under a root, with flags."""

from __future__ import annotations

import json
import logging
import math
from dataclasses import asdict, fields
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from PIL import Image

from src.qc.annotation_qc import (
    REPAIR_DROPPED,
    REPAIR_SKIPPED,
    AnnotationMeasures,
    check_stage,
    largest_overlaps,
    measure_annotation,
    overlap_pairs,
    tissue_share,
)
from src.qc.image_quality import tissue_mask

LOG = logging.getLogger(__name__)

SLIP_TRACE_RATIO = 4.0
REVIEW_TRACE_RATIO = 2.0
OVERLAP_SHARE = 0.05
SMALL_DIAMETER_UM = 50.0
LARGE_DIAMETER_UM = 500.0
IRREGULAR_SOLIDITY = 0.8
OFF_TISSUE_SHARE = 0.5

COLUMNS = ("slide", "cut", "feature", "feature_id", "assigned", "cut_excluded", "stage",
           "standard_name", *(field.name for field in fields(AnnotationMeasures)),
           "overlap_share", "overlap_with", "overlaps_not_computed", "tissue_share")
INTEGER_COLUMNS = ("feature", "stage", "large_pieces", "overlap_with", "overlaps_not_computed")
MEASURED_COLUMNS = ("equivalent_diameter_um", "overlap_share", "tissue_share")
FLAGS = ("slip", "slip_review", "broken_outline", "overlap", "small", "large",
         "stage0_irregular", "off_tissue", "bad_stage", "unmeasured", "unassigned")
THRESHOLDS = {
    "slip_trace_ratio_above": SLIP_TRACE_RATIO,
    "slip_review_trace_ratio_from": REVIEW_TRACE_RATIO,
    "overlap_share_above": OVERLAP_SHARE,
    "small_diameter_um_below": SMALL_DIAMETER_UM,
    "large_diameter_um_from": LARGE_DIAMETER_UM,
    "stage0_irregular_solidity_below": IRREGULAR_SOLIDITY,
    "off_tissue_share_below": OFF_TISSUE_SHARE,
}


def annotation_table(cuts_root: str | Path, excluded_cuts: frozenset[str] = frozenset()
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every annotation of each ``<slide>/`` under ``cuts_root``, and every overlap;
    an id the remap left out of every cut gets an id-only ``unassigned`` row."""
    if not Path(cuts_root).is_dir():
        raise ValueError(f"{cuts_root} is not a directory")
    slide_dirs = []
    for path in sorted(Path(cuts_root).iterdir()):
        if (path / f"{path.name}_cuts.json").is_file():
            slide_dirs.append(path)
        elif path.is_dir():
            LOG.warning("%s has no %s_cuts.json; skipped", path, path.name)
    if not slide_dirs:
        raise ValueError(f"{cuts_root} has no <slide>/<slide>_cuts.json")
    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    seen_cuts: set[str] = set()
    for slide_dir in slide_dirs:
        slide_rows, slide_pairs, slide_cuts = _slide_rows(slide_dir, excluded_cuts)
        rows += slide_rows
        pairs += slide_pairs
        seen_cuts |= slide_cuts
    slides = {slide_dir.name for slide_dir in slide_dirs}
    for cut_name in sorted(excluded_cuts - seen_cuts):
        if cut_name.rsplit("_cut", 1)[0] in slides:
            LOG.warning("%s is listed as excluded but its slide has no such cut", cut_name)
    table = pd.DataFrame(rows, columns=COLUMNS)
    table = table.astype({column: "Int64" for column in INTEGER_COLUMNS} | {"assigned": bool})
    annotations = add_flags(table)
    overlaps = pd.DataFrame(pairs, columns=["slide", "cut", "cut_excluded", "first", "second",
                                            "share"])
    return annotations, overlaps


def add_flags(annotations: pd.DataFrame) -> pd.DataFrame:
    """The table with one boolean column per flag; a missing measure raises only ``unmeasured``."""
    flags = {
        "slip": annotations["trace_ratio"] > SLIP_TRACE_RATIO,
        "slip_review": annotations["trace_ratio"].between(REVIEW_TRACE_RATIO, SLIP_TRACE_RATIO),
        "broken_outline": annotations["repair"] == REPAIR_DROPPED,
        "overlap": annotations["overlap_share"] > OVERLAP_SHARE,
        "small": annotations["equivalent_diameter_um"] < SMALL_DIAMETER_UM,
        "large": annotations["equivalent_diameter_um"] >= LARGE_DIAMETER_UM,
        "stage0_irregular": (annotations["stage"] == 0)
        & (annotations["solidity"] < IRREGULAR_SOLIDITY),
        "off_tissue": annotations["tissue_share"] < OFF_TISSUE_SHARE,
        "bad_stage": annotations["assigned"] & ~annotations["standard_name"].astype(bool),
        "unmeasured": annotations["assigned"] & (
            (annotations["repair"] == REPAIR_SKIPPED)
            | annotations[list(MEASURED_COLUMNS)].isna().any(axis=1)
            | (annotations["overlaps_not_computed"] > 0)),
        "unassigned": ~annotations["assigned"],
    }
    return annotations.assign(**{name: flag.fillna(False).astype(bool)
                                 for name, flag in flags.items()})


def summarise(annotations: pd.DataFrame, overlaps: pd.DataFrame) -> dict[str, Any]:
    """Counts per flag, stage and repair outcome, and the thresholds behind the flags."""
    assigned = annotations[annotations["assigned"]]
    in_excluded_cut = annotations["cut_excluded"].eq(True)
    return {
        "annotations": int(len(assigned)),
        "unassigned": int((~annotations["assigned"]).sum()),
        "slides_with_annotations": int(assigned["slide"].nunique()),
        "cuts_with_annotations": int(assigned["cut"].nunique()),
        "excluded_cuts_with_annotations": int(annotations.loc[in_excluded_cut, "cut"].nunique()),
        "flags": {flag: int(annotations[flag].sum()) for flag in FLAGS},
        "flags_in_excluded_cuts": {flag: int(annotations.loc[in_excluded_cut, flag].sum())
                                   for flag in FLAGS},
        "stages": {_stage_key(stage): int(count) for stage, count in
                   assigned["stage"].value_counts(dropna=False).sort_index().items()},
        "repair": {outcome: int(count)
                   for outcome, count in assigned["repair"].value_counts().items()},
        "overlap_pairs": int(overlaps["share"].notna().sum()),
        "overlap_pairs_above_threshold": int((overlaps["share"] > OVERLAP_SHARE).sum()),
        "overlap_pairs_not_computed": int(overlaps["share"].isna().sum()),
        "thresholds": THRESHOLDS,
    }


def _slide_rows(slide_dir: Path, excluded_cuts: frozenset[str]
                ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], set[str]]:
    slide = slide_dir.name
    manifest = slide_dir / f"{slide}_cuts.json"
    cuts = _read_json(manifest)
    mpp = [cuts.get(key) for key in ("mpp_x", "mpp_y")]
    if not all(_positive_number(value) for value in mpp):
        raise ValueError(f"{manifest}: mpp_x and mpp_y must be positive numbers, not {mpp}")
    if not (isinstance(cuts.get("cuts"), list)
            and all(isinstance(cut, dict) and isinstance(cut.get("name"), str)
                    for cut in cuts["cuts"])):
        raise ValueError(f"{manifest}: cuts must be a list of entries with a name")
    rows: list[dict[str, Any]] = []
    pairs: list[dict[str, Any]] = []
    for cut in cuts["cuts"]:
        if not cut.get("preview_path"):
            raise ValueError(f"{manifest}: cut {cut['name']} has no preview_path")
        size = cut.get("level0_size")
        if not (isinstance(size, list) and len(size) == 2
                and all(_positive_number(side) for side in size)):
            raise ValueError(f"{manifest}: cut {cut['name']} has level0_size {size}, "
                             "not two positive numbers")
        cut_rows, cut_pairs = _cut_rows(slide_dir, slide, cut, *mpp)
        excluded = cut["name"] in excluded_cuts
        rows += [{**row, "cut_excluded": excluded} for row in cut_rows]
        pairs += [{**pair, "cut_excluded": excluded} for pair in cut_pairs]
    remap = _read_json(slide_dir / f"{slide}_remap_report.json")
    rows += [{"slide": slide, "feature_id": feature_id, "assigned": False}
             for feature_id in _list_in(remap, "unassigned_ids",
                                        slide_dir / f"{slide}_remap_report.json")]
    return rows, pairs, {cut["name"] for cut in cuts["cuts"]}


def _cut_rows(slide_dir: Path, slide: str, cut: dict[str, Any], mpp_x: float, mpp_y: float
              ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    name = cut["name"]
    geojson = slide_dir / f"{name}_annotations.geojson"
    features = _list_in(_read_json(geojson), "features", geojson)
    tissue, scale_x, scale_y = _preview_tissue(slide_dir / cut["preview_path"],
                                               cut["level0_size"])
    rows, shapes = [], {}
    for position, feature in enumerate(features):
        feature = feature if isinstance(feature, dict) else {}
        measures, shape = measure_annotation(feature.get("geometry"), mpp_x, mpp_y)
        stage = check_stage(feature.get("properties"))
        shapes[position] = shape
        rows.append({"slide": slide, "cut": name, "feature": position,
                     "feature_id": feature.get("id"), "assigned": True,
                     "stage": stage.stage, "standard_name": stage.standard_name,
                     **asdict(measures),
                     "tissue_share": tissue_share(shape, tissue, scale_x, scale_y)})
    pairs = overlap_pairs(shapes)
    largest = largest_overlaps(pairs)
    for row in rows:
        pair = largest.get(row["feature"])
        shape = shapes[row["feature"]]
        measured = shape is not None and shape.area > 0.0
        not_computed = sum(math.isnan(other.share) for other in pairs
                           if row["feature"] in (other.first, other.second))
        row["overlap_share"] = (pair.share if pair
                                else 0.0 if measured and not not_computed else math.nan)
        row["overlap_with"] = (pair.second if pair.first == row["feature"] else pair.first
                               ) if pair else None
        row["overlaps_not_computed"] = not_computed
    return rows, [{"slide": slide, "cut": name, "first": pair.first, "second": pair.second,
                   "share": pair.share} for pair in pairs]


def _preview_tissue(preview_path: Path, level0_size: list[int]
                    ) -> tuple[np.ndarray, float, float]:
    if not preview_path.is_file():
        raise ValueError(f"{preview_path} is missing")
    with Image.open(preview_path) as preview:
        image = np.asarray(preview.convert("RGB"))
    height, width = image.shape[:2]
    scale_x, scale_y = width / level0_size[0], height / level0_size[1]
    if not _one_downsample_fits(level0_size, (width, height)):
        raise ValueError(f"{preview_path} is {width} x {height} px for a {level0_size[0]} x "
                         f"{level0_size[1]} px cut: the axes are scaled differently")
    return tissue_mask(image), scale_x, scale_y


def _one_downsample_fits(level0_size: list[int], preview_size: tuple[int, int]) -> bool:
    """Whether one downsample d gives both preview sides as ``max(1, int(side / d))``."""
    low, high = 0.0, math.inf
    for level0, preview in zip(level0_size, preview_size):
        low = max(low, level0 / (preview + 1))
        if preview > 1:
            high = min(high, level0 / preview)
    return low < high


def _positive_number(value: Any) -> bool:
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value > 0)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise ValueError(f"{path} is missing")
    try:
        content = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise ValueError(f"{path} is not readable JSON: {error}") from error
    if not isinstance(content, dict):
        raise ValueError(f"{path} does not hold a JSON object")
    return content


def _list_in(content: dict[str, Any], key: str, path: Path) -> list[Any]:
    if not isinstance(content.get(key), list):
        raise ValueError(f"{path}: {key} must be a list")
    return content[key]


def _stage_key(stage: Any) -> str:
    return "none" if pd.isna(stage) else str(int(stage))

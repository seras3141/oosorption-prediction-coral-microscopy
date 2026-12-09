"""Per-annotation QC measurements on hand-drawn outlines whose numbers can be checked on paper."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shapely.errors import GEOSException

from src.data_preparation.annotation_geometry import canonical_geometry
from src.qc import annotation_qc
from src.qc.annotation_qc import (
    REPAIR_DROPPED,
    REPAIR_KEPT,
    REPAIR_SKIPPED,
    StageCheck,
    check_stage,
    measure_geometry,
)

MPP = 0.5
BOWTIE = [[0, 0], [10, 10], [10, 0], [0, 10]]
SQUARE_WITH_SLIVER_LOOP = [
    [10, 0], [110, 0], [110, 100], [10, 100], [10, 50], [9, 49], [9, 51], [10, 50],
]


def _line(coordinates: list[list[float]]) -> dict:
    return {"type": "LineString", "coordinates": coordinates}


def _circle(radius: float, points: int = 2000) -> list[list[float]]:
    angles = [2 * math.pi * i / points for i in range(points)]
    return [[radius * math.cos(angle), radius * math.sin(angle)] for angle in angles]


def _scribble(turns: int = 12) -> list[list[float]]:
    return [[(-1) ** i * 10 + i, (-1) ** (i // 2) * 10] for i in range(4 * turns)]


def test_a_circle_has_a_trace_ratio_of_one_and_its_true_diameter() -> None:
    measures = measure_geometry(_line(_circle(100)), MPP, MPP)

    assert measures.trace_ratio == pytest.approx(1.0, abs=1e-3)
    assert measures.equivalent_diameter_um == pytest.approx(100.0, rel=1e-3)
    assert measures.solidity == pytest.approx(1.0, abs=1e-3)
    assert measures.bbox_extent_um == pytest.approx(100.0, rel=1e-3)
    assert not measures.self_intersecting
    assert measures.large_pieces == 1
    assert measures.repair == REPAIR_KEPT


def test_the_trace_ratio_counts_the_whole_drawn_line_and_every_repaired_piece() -> None:
    measures = measure_geometry(_line(BOWTIE), MPP, MPP)

    drawn = 2 * 10 + 2 * 10 * math.sqrt(2)
    assert measures.area_px == pytest.approx(50.0)
    assert measures.drawn_length_px == pytest.approx(drawn)
    assert measures.trace_ratio == pytest.approx(drawn / (2 * math.sqrt(math.pi * 50.0)))
    assert measures.large_pieces == 2
    assert measures.self_intersecting


def test_an_outline_canonical_geometry_drops_is_still_measured() -> None:
    measures = measure_geometry(_line(_scribble()), MPP, MPP)

    assert measures.repair == REPAIR_DROPPED
    assert "pieces" in measures.repair_reason
    assert measures.trace_ratio > 4
    assert measures.large_pieces > 1


def test_a_sliver_loop_is_measured_with_its_sliver_but_counts_as_one_large_piece() -> None:
    measures = measure_geometry(_line(SQUARE_WITH_SLIVER_LOOP), MPP, MPP)

    assert measures.repair == REPAIR_KEPT
    assert measures.area_px == pytest.approx(10_001.0)
    assert measures.large_pieces == 1
    assert measures.self_intersecting


def test_hull_and_extent_come_from_the_line_as_drawn() -> None:
    square_with_spur = _line([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0], [-5, 0]])

    measures = measure_geometry(square_with_spur, MPP, MPP)

    assert measures.area_px == pytest.approx(100.0)
    assert measures.solidity == pytest.approx(100.0 / 125.0)
    assert measures.bbox_extent_um == pytest.approx(15 * MPP)


def test_a_line_that_retraces_itself_counts_as_self_intersecting() -> None:
    overshoot = _line([[0, 0], [10, 0], [10, 10], [0, 10], [0, 0], [1, 0]])

    measures = measure_geometry(overshoot, MPP, MPP)

    assert measures.repair == REPAIR_KEPT
    assert measures.large_pieces == 1
    assert measures.self_intersecting


def test_size_uses_both_pixel_dimensions() -> None:
    square = _line([[0, 0], [40, 0], [40, 10], [0, 10]])

    measures = measure_geometry(square, 0.5, 2.0)

    assert measures.equivalent_diameter_um == pytest.approx(2 * math.sqrt(400 / math.pi))
    assert measures.bbox_extent_um == pytest.approx(20.0)


def test_a_polygon_with_a_hole_is_measured_without_the_hole() -> None:
    shell = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    hole = [[4, 4], [6, 4], [6, 6], [4, 6], [4, 4]]

    measures = measure_geometry({"type": "Polygon", "coordinates": [shell, hole]}, MPP, MPP)

    assert measures.area_px == pytest.approx(96.0)
    assert measures.drawn_length_px == pytest.approx(48.0)


@pytest.mark.parametrize("holes, area", [
    ([[[20, 0], [22, 0], [22, 2], [20, 2]]], 100.0),
    ([[[2, 2], [6, 2], [6, 6], [2, 6]], [[4, 4], [8, 4], [8, 8], [4, 8]]], 72.0),
])
def test_holes_are_cut_as_canonical_geometry_cuts_them(holes, area: float) -> None:
    shell = [[0, 0], [10, 0], [10, 10], [0, 10]]
    geometry = {"type": "Polygon", "coordinates": [shell, *holes]}

    measures = measure_geometry(geometry, MPP, MPP)

    assert measures.repair == REPAIR_KEPT
    assert measures.area_px == pytest.approx(canonical_geometry(geometry).area)
    assert measures.area_px == pytest.approx(area)
    assert measures.large_pieces == 1


def test_a_hole_crossing_its_shell_counts_as_self_intersecting() -> None:
    shell = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    hole = [[8, 4], [12, 4], [12, 6], [8, 6], [8, 4]]

    measures = measure_geometry({"type": "Polygon", "coordinates": [shell, hole]}, MPP, MPP)

    assert measures.self_intersecting


def test_every_part_of_a_multipolygon_is_measured() -> None:
    left = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    right = [[20, 0], [30, 0], [30, 10], [20, 10], [20, 0]]

    measures = measure_geometry({"type": "MultiPolygon", "coordinates": [[left], [right]]},
                                MPP, MPP)

    assert measures.area_px == pytest.approx(200.0)
    assert measures.drawn_length_px == pytest.approx(80.0)
    assert measures.large_pieces == 2
    assert measures.bbox_extent_um == pytest.approx(30 * MPP)
    assert measures.trace_ratio == pytest.approx(40 / (2 * math.sqrt(math.pi * 100)))
    assert not measures.self_intersecting


def test_the_trace_ratio_is_the_worst_outline_s() -> None:
    square = [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]]
    loop = [[20, 0], [30, 0], [30, 10], [20, 10], [20, 0], [21, 1], [29, 1], [29, 9], [21, 9]]

    measures = measure_geometry({"type": "MultiPolygon", "coordinates": [[square], [loop]]},
                                MPP, MPP)

    loop_alone = measure_geometry({"type": "Polygon", "coordinates": [loop]}, MPP, MPP)
    assert measures.trace_ratio == pytest.approx(loop_alone.trace_ratio)
    assert measures.trace_ratio > 1.2


@pytest.mark.parametrize("geometry", [
    {"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [10, 10], [0, 10]],
                                        [[0, 0], [2, 1], [1, 2]]]},
    {"type": "MultiPolygon", "coordinates": [[[[0, 0], [10, 0], [10, 10], [0, 10]]],
                                             [[[10, 0], [20, 0], [20, 10], [10, 10]]]]},
])
def test_rings_that_only_touch_do_not_count_as_self_intersecting(geometry) -> None:
    assert not measure_geometry(geometry, MPP, MPP).self_intersecting


def _square(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


@pytest.mark.parametrize("geometry", [
    {"type": "MultiPolygon", "coordinates": [[_square(0, 0, 10, 10)], [_square(2, 2, 4, 4)]]},
    {"type": "MultiPolygon", "coordinates": [[_square(0, 0, 10, 10)], [_square(0, 0, 10, 10)]]},
    {"type": "Polygon", "coordinates": [_square(0, 0, 10, 10), _square(1, 1, 8, 8),
                                        _square(2, 2, 4, 4)]},
])
def test_nested_or_repeated_rings_count_as_self_intersecting(geometry) -> None:
    assert measure_geometry(geometry, MPP, MPP).self_intersecting


def test_an_island_inside_another_outline_s_hole_does_not_count_as_self_intersecting() -> None:
    lake = [_square(0, 0, 10, 10), _square(2, 2, 8, 8)]
    island = [_square(4, 4, 6, 6)]

    measures = measure_geometry({"type": "MultiPolygon", "coordinates": [lake, island]},
                                MPP, MPP)

    assert measures.area_px == pytest.approx(68.0)
    assert not measures.self_intersecting


@pytest.mark.parametrize("hole", [_square(0, 0, 10, 10), _square(-1, -1, 11, 11)])
def test_a_hole_covering_its_shell_counts_as_self_intersecting(hole) -> None:
    geometry = {"type": "MultiPolygon",
                "coordinates": [[_square(0, 0, 10, 10), hole], [_square(20, 0, 30, 10)]]}

    measures = measure_geometry(geometry, MPP, MPP)

    assert measures.area_px == pytest.approx(100.0)
    assert measures.drawn_length_px == pytest.approx(40.0)
    assert measures.bbox_extent_um == pytest.approx(10 * MPP)
    assert measures.solidity == pytest.approx(1.0)
    assert measures.self_intersecting


@pytest.mark.parametrize("geometry", [
    {"type": "Polygon", "coordinates": [_square(0, 0, 10, 10), _square(100, 100, 102, 102)]},
    {"type": "MultiPolygon", "coordinates": [[_square(0, 0, 10, 10)],
                                             [[[20, 0], [21, 1], [22, 2]]]]},
    {"type": "MultiPolygon", "coordinates": [[_square(0, 0, 10, 10)],
                                             [[[20, 0], [21, 1], [20, 0], [21, 1]]]]},
])
def test_rings_canonical_geometry_ignores_are_not_measured(geometry) -> None:
    measures = measure_geometry(geometry, MPP, MPP)

    assert measures.repair == REPAIR_KEPT
    assert measures.area_px == pytest.approx(100.0)
    assert measures.drawn_length_px == pytest.approx(40.0)
    assert measures.bbox_extent_um == pytest.approx(10 * MPP)
    assert measures.solidity == pytest.approx(1.0)
    assert not measures.self_intersecting


def test_a_hole_without_area_is_ignored_as_canonical_geometry_ignores_it() -> None:
    shell = [[0, 0], [10, 0], [10, 10], [0, 10]]
    flat_hole = [[2, 2], [3, 3], [4, 4]]
    hole = [[6, 6], [7, 6], [7, 7], [6, 7]]

    measures = measure_geometry({"type": "Polygon", "coordinates": [shell, flat_hole, hole]},
                                MPP, MPP)

    assert measures.area_px == pytest.approx(99.0)
    assert measures.drawn_length_px == pytest.approx(44.0)
    assert not measures.self_intersecting


def test_a_shapely_error_while_measuring_gives_nan_measures(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise GEOSException("TopologyException")

    monkeypatch.setattr(annotation_qc, "unary_union", fail)

    measures = measure_geometry(_line(BOWTIE[:3]), MPP, MPP)

    assert measures.repair == REPAIR_KEPT
    assert math.isnan(measures.area_px)


@pytest.mark.parametrize("geometry", [
    None,
    {"type": "Point", "coordinates": [1, 2]},
    _line([[0, 0], [1, 1]]),
    _line([[0, 0], [1, 1], [2, 2]]),
    _line([[0, 0], ["a", 1], [2, 0]]),
])
def test_unreadable_or_arealess_geometry_is_skipped_and_measured_as_nan(geometry) -> None:
    measures = measure_geometry(geometry, MPP, MPP)

    assert measures.repair == REPAIR_SKIPPED
    assert measures.repair_reason
    assert measures.self_intersecting is None
    assert math.isnan(measures.trace_ratio)
    assert math.isnan(measures.equivalent_diameter_um)
    assert measures.large_pieces is None


@pytest.mark.parametrize("properties, expected", [
    ({"name": "Oosorption Stage 0"}, StageCheck(0, True)),
    ({"name": "Oosorption Stage 4"}, StageCheck(4, True)),
    ({"name": "oosorption stage 3"}, StageCheck(3, False)),
    ({"name": "Oosorption Stage 3 "}, StageCheck(3, False)),
    ({"name": "Oosorption Stage 5"}, StageCheck(None, False)),
    ({"classification": {"name": "Stage 2"}}, StageCheck(2, False)),
    ({"name": "Oosorption Stage 3",
      "metadata": {"ANNOTATION_DESCRIPTION": "Oosorption Stage 0"}}, StageCheck(0, False)),
    ({"name": "Oosorption Stage 3",
      "metadata": {"ANNOTATION_DESCRIPTION": "Oosorption Stage 5"}}, StageCheck(None, False)),
    ({"name": "Oosorption Stage 3",
      "metadata": {"ANNOTATION_DESCRIPTION": "Oosorption Stage 3"}}, StageCheck(3, True)),
    ({}, StageCheck(None, False)),
    (None, StageCheck(None, False)),
    (["Oosorption Stage 3"], StageCheck(None, False)),
])
def test_stage_check(properties, expected: StageCheck) -> None:
    assert check_stage(properties) == expected

"""Synthetic tests for the canonical annotation geometry shared by labels and exports."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest
from shapely import make_valid
from shapely.geometry import Polygon

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from shapely.errors import GEOSException

from src.data_preparation import annotation_geometry
from src.data_preparation.annotation_geometry import BrokenOutlineError, canonical_geometry

BOWTIE = [[0, 0], [10, 10], [10, 0], [0, 10]]
SQUARE_WITH_SLIVER_LOOP = [
    [10, 0], [110, 0], [110, 100], [10, 100], [10, 50], [9, 49], [9, 51], [10, 50],
]
SQUARE_WITH_SLIVER_LOOP_AND_SPUR = SQUARE_WITH_SLIVER_LOOP + [[10, 0], [5, 0]]
SQUARE_WITH_LARGE_LOOP = [
    [10, 0], [110, 0], [110, 100], [10, 100], [10, 50], [-20, 20], [-20, 80], [10, 50],
]


def _ring(coords: list[list[float]]) -> dict:
    return {"type": "LineString", "coordinates": coords}


def _square(x0: float, y0: float, x1: float, y1: float) -> list[list[float]]:
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]


def test_piece_under_one_percent_is_deleted() -> None:
    assert len(make_valid(Polygon(SQUARE_WITH_SLIVER_LOOP)).geoms) == 2

    geometry = canonical_geometry(_ring(SQUARE_WITH_SLIVER_LOOP))

    assert geometry.geom_type == "Polygon"
    assert geometry.area == pytest.approx(10_000.0)


@pytest.mark.parametrize(
    "coords", [BOWTIE, SQUARE_WITH_LARGE_LOOP], ids=["equal-lobes", "nine-percent-loop"]
)
def test_outline_with_two_large_pieces_is_rejected(coords: list[list[float]]) -> None:
    """buffer(0) would quietly keep one lobe of these; the annotation is dropped instead."""
    with pytest.raises(ValueError, match="breaks into 2 pieces of 1% or more"):
        canonical_geometry(_ring(coords))


def test_outline_with_no_piece_of_one_percent_is_rejected() -> None:
    """A 101-point star crosses itself so often that every piece is under 1%."""
    star = [
        [100 * math.cos(2 * math.pi * k * 50 / 101), 100 * math.sin(2 * math.pi * k * 50 / 101)]
        for k in range(101)
    ]

    with pytest.raises(ValueError, match="none of them 1% of its area"):
        canonical_geometry(_ring(star))


def test_doubly_wound_trace_is_rejected() -> None:
    """Winding twice makes make_valid cut the inside out as a hole, leaving a thin ring."""
    doubly_wound = [[0, 0], [100, 0], [100, 100], [0, 100], [0, 2], [98, 2], [98, 98], [2, 98], [2, -2]]

    with pytest.raises(ValueError, match="around a hole of 1% or more"):
        canonical_geometry(_ring(doubly_wound))


def test_pieces_nested_in_a_geometry_collection_are_found() -> None:
    repaired = make_valid(Polygon(SQUARE_WITH_SLIVER_LOOP_AND_SPUR))
    assert repaired.geom_type == "GeometryCollection"
    assert "MultiPolygon" in {member.geom_type for member in repaired.geoms}

    geometry = canonical_geometry(_ring(SQUARE_WITH_SLIVER_LOOP_AND_SPUR))

    assert geometry.geom_type == "Polygon"
    assert geometry.area == pytest.approx(10_000.0)


def test_unclosed_ring_is_closed() -> None:
    geometry = canonical_geometry(_ring([[0, 0], [10, 0], [0, 10]]))

    assert geometry.area == pytest.approx(50.0)


def test_unclosed_polygon_ring_is_closed() -> None:
    """The ring helper the labels used before closed Polygon rings; keep accepting them."""
    geometry = canonical_geometry({"type": "Polygon", "coordinates": [[[0, 0], [10, 0], [0, 10]]]})

    assert geometry.area == pytest.approx(50.0)


def test_polygon_hole_is_kept() -> None:
    geometry = canonical_geometry(
        {"type": "Polygon", "coordinates": [_square(0, 0, 10, 10), _square(4, 4, 6, 6)]}
    )

    assert geometry.area == pytest.approx(96.0)


@pytest.mark.parametrize(
    "hole",
    [[[1, 1], [2, 2]], _square(20, 20, 30, 30)],
    ids=["two-point-hole", "hole-outside-the-shell"],
)
def test_unusable_hole_leaves_the_shell_intact(hole: list[list[float]]) -> None:
    geometry = canonical_geometry({"type": "Polygon", "coordinates": [_square(0, 0, 10, 10), hole]})

    assert geometry.geom_type == "Polygon"
    assert geometry.area == pytest.approx(100.0)


def test_hole_that_splits_the_outline_is_a_broken_outline() -> None:
    strip_across = [[-1, 4.5], [11, 4.5], [11, 5.5], [-1, 5.5], [-1, 4.5]]

    with pytest.raises(BrokenOutlineError, match="breaks into 2 pieces"):
        canonical_geometry(
            {"type": "Polygon", "coordinates": [_square(0, 0, 10, 10), strip_across]}
        )


def test_shapely_failure_becomes_a_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Callers skip a feature on ValueError; any other error would abort a whole run."""
    def fail(_geometry):
        raise GEOSException("TopologyException: side location conflict")

    monkeypatch.setattr(annotation_geometry, "make_valid", fail)

    with pytest.raises(ValueError, match="geometry repair failed"):
        canonical_geometry(_ring([[0, 0], [10, 0], [10, 10], [0, 10]]))


def test_clean_multipolygon_keeps_every_part() -> None:
    """The rule is per drawn outline: separate clean parts are not a broken outline."""
    geometry = canonical_geometry(
        {
            "type": "MultiPolygon",
            "coordinates": [[_square(0, 0, 10, 10)], [_square(50, 50, 60, 60)]],
        }
    )

    assert geometry.geom_type == "MultiPolygon"
    assert geometry.area == pytest.approx(200.0)


def test_overlapping_multipolygon_parts_are_merged_into_a_valid_shape() -> None:
    geometry = canonical_geometry(
        {
            "type": "MultiPolygon",
            "coordinates": [[_square(0, 0, 10, 10)], [_square(5, 5, 15, 15)]],
        }
    )

    assert geometry.is_valid
    assert geometry.area == pytest.approx(175.0)


@pytest.mark.parametrize(
    "geometry",
    [
        _ring([[0, 0, 7.5], [10, 0, 7.5], [10, 10, 7.5], [0, 10, 7.5]]),
        {"type": "Polygon", "coordinates": [[[0, 0, 1], [10, 0, 1], [10, 10, 1], [0, 10, 1], [0, 0, 1]]]},
    ],
    ids=["linestring", "polygon"],
)
def test_z_values_are_dropped(geometry: dict) -> None:
    result = canonical_geometry(geometry)

    assert not result.has_z
    assert result.area == pytest.approx(100.0)


@pytest.mark.parametrize(
    ("geometry", "reason"),
    [
        ([1], "not a GeoJSON object"),
        ({"type": "Point", "coordinates": [0, 0]}, "unsupported geometry type"),
        ({"type": "LineString", "coordinates": []}, "no coordinates"),
        (_ring([[0, 0], [1, 1]]), "too few for a polygon"),
        (_ring([[0, 0], [1, 1], [2, 2]]), "no polygonal area"),
        ({"type": "Polygon", "coordinates": [[[0, 0], [1, 0]]]}, "too few for a polygon"),
        ({"type": "Polygon", "coordinates": [[[0, 0], [1, 0], ["x", 1]]]}, "could not convert"),
        (_ring([{"x": 0}, {"x": 1}, {"x": 2}]), "unreadable LineString"),
        (_ring([[0, 0], [10**400, 0], [0, 1]]), "unreadable LineString"),
        (_ring([[0, 0], [1, 0], [float("nan"), 1], [0, 1]]), "non-finite coordinate"),
        (_ring([[0, 0], [1, 0], [float("inf"), 1], [0, 1]]), "non-finite coordinate"),
    ],
    ids=["not-a-dict", "point", "empty", "two-points", "collinear", "short-polygon-ring", "non-numeric",
         "point-as-object", "overflow", "nan", "inf"],
)
def test_unusable_geometry_raises_with_a_reason(geometry: dict, reason: str) -> None:
    with pytest.raises(ValueError, match=reason):
        canonical_geometry(geometry)

"""Per-annotation measurements for the annotation QC report, in cut-local pixels.

Kept free of ``torch`` so the report runs without the ML stack.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from itertools import combinations
from typing import Any

from shapely import make_valid
from shapely.errors import ShapelyError
from shapely.geometry import LineString, MultiPoint, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from src.data_preparation.annotation_geometry import (
    MIN_PIECE_FRACTION,
    MIN_RING_COORDS,
    BrokenOutlineError,
    Ring,
    canonical_geometry,
    drawn_outlines,
    polygonal_parts,
)
from src.data_preparation.annotations import extract_stage

REPAIR_KEPT = "kept"
REPAIR_DROPPED = "dropped"
REPAIR_SKIPPED = "skipped"
STAGES = range(5)
STANDARD_STAGE_NAME = re.compile(r"Oosorption Stage [0-4]")


@dataclass(frozen=True)
class AnnotationMeasures:
    """Shape measurements of one annotation; NaN or None where it cannot be measured."""

    repair: str
    repair_reason: str
    area_px: float
    drawn_length_px: float
    trace_ratio: float
    equivalent_diameter_um: float
    solidity: float
    bbox_extent_um: float
    self_intersecting: bool | None
    large_pieces: int | None


@dataclass(frozen=True)
class StageCheck:
    """The parsed stage, and whether the name is the standard one for that stage."""

    stage: int | None
    standard_name: bool


def measure_geometry(geometry: Any, mpp_x: float, mpp_y: float) -> AnnotationMeasures:
    """Measure the rings ``canonical_geometry`` uses, keeping every repaired piece.

    Trace ratio: an outline's drawn length over the circumference of a circle of its area,
    worst outline reported.

    Examples
    --------
    >>> square = {"type": "LineString", "coordinates": [[0, 0], [4, 0], [4, 4], [0, 4]]}
    >>> measures = measure_geometry(square, 0.5, 0.5)
    >>> measures.repair, measures.area_px, measures.bbox_extent_um
    ('kept', 16.0, 2.0)
    >>> round(measures.trace_ratio, 3)
    1.128
    """
    repair, reason = _repair_outcome(geometry)
    try:
        return _measure(_outlines(geometry), mpp_x, mpp_y, repair, reason)
    except (ValueError, ShapelyError):
        return _unmeasured(repair, reason)


def _measure(outlines: list[tuple[Ring, list[Ring]]], mpp_x: float, mpp_y: float,
             repair: str, reason: str) -> AnnotationMeasures:
    kept = [(shell, holes, pieces) for shell, holes in outlines
            if (pieces := _repaired_pieces(shell, holes))]
    if not kept:
        return _unmeasured(repair, reason)

    area = float(unary_union([piece for _, _, pieces in kept for piece in pieces]).area)
    rings = [_closed(ring) for shell, holes, _ in kept for ring in (shell, *holes)]
    drawn = MultiPoint([point for ring in rings for point in ring.coords])
    min_x, min_y, max_x, max_y = drawn.bounds
    return AnnotationMeasures(
        repair=repair,
        repair_reason=reason,
        area_px=area,
        drawn_length_px=sum(ring.length for ring in rings),
        trace_ratio=max(_trace_ratio(shell, holes, pieces) for shell, holes, pieces in kept),
        equivalent_diameter_um=2 * math.sqrt(area * mpp_x * mpp_y / math.pi),
        solidity=area / drawn.convex_hull.area,
        bbox_extent_um=max((max_x - min_x) * mpp_x, (max_y - min_y) * mpp_y),
        self_intersecting=_crosses(outlines),
        large_pieces=sum(_count_large(pieces) for _, _, pieces in kept),
    )


def _unmeasured(repair: str, reason: str) -> AnnotationMeasures:
    return AnnotationMeasures(repair, reason, math.nan, math.nan, math.nan, math.nan,
                              math.nan, math.nan, None, None)


def check_stage(properties: dict[str, Any] | None) -> StageCheck:
    """Parse the stage; a standard name is ``Oosorption Stage N`` for that same stage.

    Examples
    --------
    >>> check_stage({"name": "Oosorption Stage 3"})
    StageCheck(stage=3, standard_name=True)
    >>> check_stage({"name": "oosorption stage 3"})
    StageCheck(stage=3, standard_name=False)
    """
    properties = properties if isinstance(properties, dict) else {}
    stage = extract_stage(properties)
    name = properties.get("name")
    stage = stage if stage in STAGES else None
    standard = (isinstance(name, str) and STANDARD_STAGE_NAME.fullmatch(name) is not None
                and extract_stage({"name": name}) == stage)
    return StageCheck(stage=stage, standard_name=standard)


def _repair_outcome(geometry: Any) -> tuple[str, str]:
    try:
        canonical_geometry(geometry)
    except BrokenOutlineError as exc:
        return REPAIR_DROPPED, str(exc)
    except ValueError as exc:
        return REPAIR_SKIPPED, str(exc)
    return REPAIR_KEPT, ""


def _outlines(geometry: Any) -> list[tuple[Ring, list[Ring]]]:
    if not isinstance(geometry, dict):
        return []
    outlines = []
    for shell, holes in drawn_outlines(geometry):
        shell_area = _enclosed_area(shell)
        if shell_area.area > 0.0:
            outlines.append((shell, [hole for hole in holes
                                     if _enclosed_area(hole).intersection(shell_area).area > 0.0]))
    return outlines


def _enclosed_area(ring: Ring) -> BaseGeometry:
    return make_valid(Polygon(ring)) if len(ring) >= MIN_RING_COORDS else Polygon()


def _repaired_pieces(shell: Ring, holes: list[Ring]) -> list[Polygon]:
    pieces = polygonal_parts(make_valid(Polygon(shell)))
    if not holes:
        return pieces
    cut = unary_union([make_valid(Polygon(hole)) for hole in holes])
    return polygonal_parts(unary_union(pieces).difference(cut))


def _trace_ratio(shell: Ring, holes: list[Ring], pieces: list[Polygon]) -> float:
    drawn_length = sum(_closed(ring).length for ring in (shell, *holes))
    return drawn_length / (2 * math.sqrt(math.pi * sum(piece.area for piece in pieces)))


def _crosses(outlines: list[tuple[Ring, list[Ring]]]) -> bool:
    if any(not _closed(ring).is_simple for shell, holes in outlines for ring in (shell, *holes)):
        return True
    outline_areas = []
    for shell, holes in outlines:
        shell_area, hole_areas = Polygon(shell), [Polygon(hole) for hole in holes]
        if any(not hole.within(shell_area) or hole.equals(shell_area) for hole in hole_areas):
            return True
        if _any_shared_area(hole_areas):
            return True
        outline_areas.append(shell_area.difference(unary_union(hole_areas)))
    return _any_shared_area(outline_areas)


def _any_shared_area(areas: list[BaseGeometry]) -> bool:
    return any(first.intersection(second).area > 0.0 for first, second in combinations(areas, 2))


def _count_large(pieces: list[Polygon]) -> int:
    total = sum(piece.area for piece in pieces)
    return sum(piece.area >= MIN_PIECE_FRACTION * total for piece in pieces)


def _closed(ring: Ring) -> LineString:
    return LineString(ring if ring[0] == ring[-1] else [*ring, ring[0]])

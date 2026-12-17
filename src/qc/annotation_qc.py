"""Per-annotation measurements for the annotation QC report, in cut-local pixels.

Kept free of ``torch`` so the report runs without the ML stack.
"""

from __future__ import annotations

import logging
import math
import re
from dataclasses import dataclass
from itertools import combinations
from typing import Any

import numpy as np
from shapely import affinity, contains_xy, intersection, make_valid, prepare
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
# Smaller shares are touching-edge rounding noise.
MIN_OVERLAP_SHARE = 1e-9
OVERLAP_RETRY_GRID_PX = 0.01
LOG = logging.getLogger(__name__)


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
    return measure_annotation(geometry, mpp_x, mpp_y)[0]


def measure_annotation(geometry: Any, mpp_x: float, mpp_y: float
                       ) -> tuple[AnnotationMeasures, BaseGeometry | None]:
    """``measure_geometry`` and the shape it measured, None when it measured nothing."""
    repair, reason = _repair_outcome(geometry)
    try:
        return _measure(_outlines(geometry), mpp_x, mpp_y, repair, reason)
    except ValueError:
        return _unmeasured(repair, reason), None
    except ShapelyError as exc:
        LOG.warning("annotation could not be measured: %s", exc)
        return _unmeasured(repair, reason), None


def _measure(outlines: list[tuple[Ring, list[Ring]]], mpp_x: float, mpp_y: float,
             repair: str, reason: str) -> tuple[AnnotationMeasures, BaseGeometry | None]:
    kept = [(shell, holes, pieces) for shell, holes in outlines
            if (pieces := _repaired_pieces(shell, holes))]
    if not kept:
        return _unmeasured(repair, reason), None

    shape = unary_union([piece for _, _, pieces in kept for piece in pieces])
    area = float(shape.area)
    rings = [_closed(ring) for shell, holes, _ in kept for ring in (shell, *holes)]
    drawn = MultiPoint([point for ring in rings for point in ring.coords])
    min_x, min_y, max_x, max_y = drawn.bounds
    measures = AnnotationMeasures(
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
    return measures, shape


def _unmeasured(repair: str, reason: str) -> AnnotationMeasures:
    return AnnotationMeasures(repair, reason, math.nan, math.nan, math.nan, math.nan,
                              math.nan, math.nan, None, None)


@dataclass(frozen=True)
class OverlapPair:
    """Two annotations of one cut and the share of the smaller one they have in common."""

    first: int
    second: int
    share: float


def overlap_pairs(shapes: dict[int, BaseGeometry | None]) -> list[OverlapPair]:
    """Every pair of annotations sharing area, NaN where not computable; keyed by feature.

    Examples
    --------
    >>> from shapely.geometry import box
    >>> overlap_pairs({0: box(0, 0, 10, 10), 1: box(9, 0, 19, 10), 2: box(19, 0, 29, 10)})
    [OverlapPair(first=0, second=1, share=0.1)]
    """
    measured = sorted((key, shape) for key, shape in shapes.items()
                      if shape is not None and shape.area > 0.0)
    pairs = []
    for (first, first_shape), (second, second_shape) in combinations(measured, 2):
        if not _bounds_meet(first_shape, second_shape):
            continue
        shared, grid_size = _shared_area(first_shape, second_shape)
        if shared is None:
            if _may_meet(first_shape, second_shape):
                LOG.warning("annotations %s and %s: overlap could not be computed",
                            first, second)
                pairs.append(OverlapPair(first, second, math.nan))
            continue
        if grid_size is not None:
            LOG.warning("annotations %s and %s: overlap computed on a %s px grid",
                        first, second, grid_size)
        share = min(shared / min(first_shape.area, second_shape.area), 1.0)
        if share > MIN_OVERLAP_SHARE:
            pairs.append(OverlapPair(first, second, share))
    return pairs


def _bounds_meet(first: BaseGeometry, second: BaseGeometry) -> bool:
    first_min_x, first_min_y, first_max_x, first_max_y = first.bounds
    second_min_x, second_min_y, second_max_x, second_max_y = second.bounds
    return (first_min_x <= second_max_x and second_min_x <= first_max_x
            and first_min_y <= second_max_y and second_min_y <= first_max_y)


def _may_meet(first: BaseGeometry, second: BaseGeometry) -> bool:
    try:
        return bool(first.relate_pattern(second, "T********"))
    except ShapelyError:
        return True


def _shared_area(first: BaseGeometry, second: BaseGeometry
                 ) -> tuple[float | None, float | None]:
    for grid_size in (None, OVERLAP_RETRY_GRID_PX):
        try:
            return float(intersection(first, second, grid_size=grid_size).area), grid_size
        except ShapelyError:
            continue
    return None, None


def largest_overlaps(pairs: list[OverlapPair]) -> dict[int, OverlapPair]:
    """For each annotation in a computed pair, the pair with the largest share."""
    largest: dict[int, OverlapPair] = {}
    for pair in pairs:
        if math.isnan(pair.share):
            continue
        for key in (pair.first, pair.second):
            if key not in largest or pair.share > largest[key].share:
                largest[key] = pair
    return largest


def tissue_share(shape: BaseGeometry | None, tissue: np.ndarray,
                 scale_x: float, scale_y: float) -> float:
    """Share of the mask pixels with their centre strictly inside the shape that are tissue.

    ``tissue`` is 2-D; any positive value is tissue. ``scale_x`` and ``scale_y`` map cut-local
    pixels to mask pixels: the mask's width and height over the cut's. Only the part of the
    shape over the mask counts. NaN when no pixel centre is inside.
    """
    if tissue.ndim != 2:
        raise ValueError(f"tissue mask must be 2-D, not of shape {tissue.shape}")
    if not all(math.isfinite(scale) and scale > 0 for scale in (scale_x, scale_y)):
        raise ValueError(f"mask scale must be finite and positive, not ({scale_x}, {scale_y})")
    if shape is None or shape.is_empty:
        return math.nan
    scaled = affinity.scale(shape, scale_x, scale_y, origin=(0, 0))
    height, width = tissue.shape
    min_x, min_y, max_x, max_y = scaled.bounds
    x0, y0 = max(math.floor(min_x), 0), max(math.floor(min_y), 0)
    x1, y1 = min(math.ceil(max_x), width), min(math.ceil(max_y), height)
    if x1 <= x0 or y1 <= y0:
        return math.nan
    prepare(scaled)
    centre_x, centre_y = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    inside = contains_xy(scaled, centre_x, centre_y)
    if not inside.any():
        return math.nan
    return float((np.asarray(tissue[y0:y1, x0:x1]) > 0)[inside].mean())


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
                                     if _shares_area_with(_enclosed_area(hole), shell_area)]))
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
    return any(_shares_area_with(first, second) for first, second in combinations(areas, 2))


def _shares_area_with(first: BaseGeometry, second: BaseGeometry) -> bool:
    shared = first.intersection(second).area
    return shared > 0.0 and shared > MIN_OVERLAP_SHARE * min(first.area, second.area)


def _count_large(pieces: list[Polygon]) -> int:
    total = sum(piece.area for piece in pieces)
    return sum(piece.area >= MIN_PIECE_FRACTION * total for piece in pieces)


def _closed(ring: Ring) -> LineString:
    return LineString(ring if ring[0] == ring[-1] else [*ring, ring[0]])

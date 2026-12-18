"""One canonical polygon per annotation, used by the tile labels and the YOLO export.

Repairs with ``make_valid``, not ``buffer(0)``, which drops wrongly oriented lobes. Pieces
under 1% are deleted; an outline left in several pieces is a scribble and is dropped.
Kept free of ``torch`` so the exports run without the ML stack.
"""

from __future__ import annotations

import math
from typing import Any

from shapely import make_valid
from shapely.errors import ShapelyError
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

MIN_PIECE_FRACTION: float = 0.01
MIN_RING_COORDS: int = 3
SUPPORTED_GEOMETRY_TYPES = ("LineString", "Polygon", "MultiPolygon")

Ring = list[tuple[float, float]]


class BrokenOutlineError(ValueError):
    """An outline that repairs into a scribble rather than one shape."""


def canonical_geometry(geometry: dict[str, Any]) -> Polygon | MultiPolygon:
    """Turn a GeoJSON annotation geometry into a valid polygonal geometry.

    Parameters
    ----------
    geometry : dict
        GeoJSON ``LineString``, ``Polygon`` or ``MultiPolygon``.

    Returns
    -------
    Polygon or MultiPolygon
        MultiPolygon only for separate input outlines.

    Raises
    ------
    BrokenOutlineError
        An outline is not one piece of at least ``MIN_PIECE_FRACTION`` of its area.
    ValueError
        The geometry is unreadable or has no area.

    Examples
    --------
    >>> square = {"type": "LineString", "coordinates": [[0, 0], [4, 0], [4, 4], [0, 4]]}
    >>> canonical_geometry(square).area
    16.0
    >>> bowtie = {"type": "LineString", "coordinates": [[0, 0], [2, 2], [2, 0], [0, 2]]}
    >>> try:
    ...     canonical_geometry(bowtie)
    ... except BrokenOutlineError as exc:
    ...     print(exc)
    outline breaks into 2 pieces of 1% or more of its area
    """
    if not isinstance(geometry, dict):
        raise ValueError(f"geometry is a {type(geometry).__name__}, not a GeoJSON object")
    try:
        parts = []
        for shell, holes in drawn_outlines(geometry):
            part = _cut_holes(_single_outline(shell), holes)
            if part is not None:
                parts.append(part)
        if not parts:
            raise ValueError("no polygonal area survives the repair")
        if len(parts) == 1:
            return parts[0]
        return unary_union(parts)
    except ShapelyError as exc:
        raise ValueError(f"geometry repair failed: {exc}") from exc


def _single_outline(shell: Ring) -> Polygon | None:
    outline = _one_piece(polygonal_parts(make_valid(Polygon(shell))))
    if outline is None:
        return None
    filled_area = Polygon(outline.exterior).area
    if any(
        Polygon(hole).area >= MIN_PIECE_FRACTION * filled_area for hole in outline.interiors
    ):
        raise BrokenOutlineError(
            f"outline crosses itself around a hole of {MIN_PIECE_FRACTION:.0%} or more "
            "of its area"
        )
    return outline


def _cut_holes(outline: Polygon | None, holes: list[Ring]) -> Polygon | None:
    usable = [hole for hole in holes if len(hole) >= MIN_RING_COORDS]
    if outline is None or not usable:
        return outline
    cut = unary_union([make_valid(Polygon(hole)) for hole in usable])
    return _one_piece(polygonal_parts(outline.difference(cut)))


def _one_piece(pieces: list[Polygon]) -> Polygon | None:
    total_area = sum(piece.area for piece in pieces)
    if total_area <= 0.0:
        return None
    large = [piece for piece in pieces if piece.area >= MIN_PIECE_FRACTION * total_area]
    if not large:
        raise BrokenOutlineError(
            f"outline breaks into {len(pieces)} pieces, none of them "
            f"{MIN_PIECE_FRACTION:.0%} of its area"
        )
    if len(large) > 1:
        raise BrokenOutlineError(
            f"outline breaks into {len(large)} pieces of {MIN_PIECE_FRACTION:.0%} or more "
            "of its area"
        )
    return large[0]


def drawn_outlines(geometry: dict[str, Any]) -> list[tuple[Ring, list[Ring]]]:
    """Each drawn outline's shell and holes, as read from a GeoJSON geometry, unrepaired."""
    geometry_type = geometry.get("type")
    coordinates = geometry.get("coordinates")
    if geometry_type not in SUPPORTED_GEOMETRY_TYPES:
        raise ValueError(f"unsupported geometry type {geometry_type!r}")
    if not coordinates:
        raise ValueError(f"{geometry_type} has no coordinates")

    try:
        if geometry_type == "LineString":
            polygons = [[coordinates]]
        elif geometry_type == "Polygon":
            polygons = [coordinates]
        else:
            polygons = coordinates
        return [_shell_and_holes(rings) for rings in polygons]
    except (TypeError, IndexError, KeyError, OverflowError) as exc:
        raise ValueError(f"unreadable {geometry_type}: {exc!r}") from exc


def _shell_and_holes(rings: list) -> tuple[Ring, list[Ring]]:
    shell, *holes = (_points(ring) for ring in rings)
    if len(shell) < MIN_RING_COORDS:
        raise ValueError(f"ring has {len(shell)} point(s), too few for a polygon")
    return shell, holes


def _points(ring: list) -> Ring:
    points = [(float(point[0]), float(point[1])) for point in ring]
    if not all(math.isfinite(value) for point in points for value in point):
        raise ValueError("ring has a non-finite coordinate")
    return points


def polygonal_parts(geometry: BaseGeometry) -> list[Polygon]:
    """The non-empty Polygons in a geometry, collections flattened."""
    if geometry.geom_type == "Polygon":
        return [geometry] if geometry.area > 0.0 else []
    if hasattr(geometry, "geoms"):
        return [polygon for member in geometry.geoms for polygon in polygonal_parts(member)]
    return []

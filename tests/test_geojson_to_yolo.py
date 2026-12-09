"""Synthetic tests for the annotation parsing in the YOLO export."""

from __future__ import annotations

import json
import logging
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.geojson_to_yolo import load_geojson

BOWTIE = [[0, 0], [10, 10], [10, 0], [0, 10]]
SQUARE_WITH_SLIVER_LOOP = [
    [10, 0], [110, 0], [110, 100], [10, 100], [10, 50], [9, 49], [9, 51], [10, 50],
]


def _feature(feature_id: str, coords: list, name: str = "Oosorption Stage 3") -> dict:
    return {
        "type": "Feature",
        "id": feature_id,
        "properties": {"name": name},
        "geometry": {"type": "LineString", "coordinates": coords},
    }


def _write(tmp_path: Path, features: list[dict]) -> Path:
    path = tmp_path / "SLIDE.geojson"
    path.write_text(json.dumps({"type": "FeatureCollection", "features": features}))
    return path


def _warnings(caplog: pytest.LogCaptureFixture) -> str:
    return " ".join(r.getMessage() for r in caplog.records if r.levelno == logging.WARNING)


def test_broken_outline_is_dropped_from_the_export(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The export used buffer(0), which would have exported one 25 px lobe of this bowtie."""
    path = _write(tmp_path, [_feature("bowtie", BOWTIE), _feature("square", SQUARE_WITH_SLIVER_LOOP)])

    with caplog.at_level(logging.WARNING, logger="geojson_to_yolo"):
        instances = load_geojson(path)

    assert [instance.feature_id for instance in instances] == ["square"]
    assert "bowtie" in _warnings(caplog)


def test_small_piece_is_deleted_from_an_exported_instance(tmp_path: Path) -> None:
    instances = load_geojson(_write(tmp_path, [_feature("square", SQUARE_WITH_SLIVER_LOOP)]))

    assert len(instances) == 1
    assert instances[0].stage == 3
    assert instances[0].polygon.geom_type == "Polygon"
    assert instances[0].polygon.area == pytest.approx(10_000.0)


def test_skipped_features_are_logged_as_warnings(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    path = _write(
        tmp_path,
        [
            _feature("no-stage", SQUARE_WITH_SLIVER_LOOP, name="other"),
            _feature("two-points", [[0, 0], [1, 1]]),
        ],
    )

    with caplog.at_level(logging.WARNING, logger="geojson_to_yolo"):
        instances = load_geojson(path)

    assert instances == []
    assert "Skipped 1 feature(s) without a stage in SLIDE.geojson" in _warnings(caplog)
    assert "two-points" in _warnings(caplog)

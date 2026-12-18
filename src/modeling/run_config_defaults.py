"""Config fields added after the first runs, at the value those runs trained under; torch-free.
Run ids leave these fields out at these values, so an entry added here changes existing run ids.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Any

from src.modeling.tile_index import DEFAULT_SPLIT_MANIFEST

FIELDS_ADDED_LATER: MappingProxyType[str, Any] = MappingProxyType({
    "split_manifest_path": DEFAULT_SPLIT_MANIFEST,
    "split_manifest_sha256": None,
    "embedding_cache_dir": None,
    "embedding_cache_sha256": None,
    "quadrant_pooling": "mean",
    "excluded_cuts": (),
    "known_empty_cuts": (),
    "cut_exclusions_applied": False,
    "oosorption_share": None,
})

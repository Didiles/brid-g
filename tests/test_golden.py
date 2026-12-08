"""Lock the directed edge_index produced by the current constructor.

The fixture was hashed once from this code, before later documentation
edits. Do not recompute it after changing ranking, stages, or builder.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from bridg import BridGConfig, build_brid_g

_FIXTURE = Path(__file__).resolve().parent / "fixtures" / "golden-edge-index.json"


def _spec() -> dict[str, object]:
    payload = json.loads(_FIXTURE.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("golden fixture must be a JSON object")
    return payload


def _as_int(value: object, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an int")
    return value


def _as_float(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a number")
    return float(value)


def _features(spec: dict[str, object]) -> np.ndarray:
    """Integer lattice from seed 0. Distances stay exact in float64."""
    n = _as_int(spec["n"], "n")
    width = _as_int(spec["d"], "d")
    scale = _as_float(spec["x_scale"], "x_scale")
    rng = np.random.default_rng(_as_int(spec["features_seed"], "features_seed"))
    order = rng.permutation(n)
    band = rng.integers(0, _as_int(spec["band_high"], "band_high"), size=n)
    out = np.zeros((n, width), dtype=np.float64)
    out[:, 0] = order.astype(np.float64) * scale
    out[:, 1] = band.astype(np.float64) * scale
    return out


def _digest(edge_index: np.ndarray) -> str:
    """SHA-256 of shape plus little-endian columns, so order is part of the lock."""
    columns = np.ascontiguousarray(edge_index, dtype="<i8")
    payload = np.array(columns.shape, dtype="<i8").tobytes() + columns.tobytes()
    return hashlib.sha256(payload).hexdigest()


def _locked(name: str) -> tuple[int, int, str]:
    entry = _spec()[name]
    if not isinstance(entry, dict):
        raise TypeError(f"{name} fixture entry must be an object")
    return int(entry["rows"]), int(entry["columns"]), str(entry["sha256"])


def test_default_edge_index_matches_golden() -> None:
    rows, columns, digest = _locked("default")
    edge_index = build_brid_g(_features(_spec()), return_networkx=False)
    assert edge_index.shape == (rows, columns)
    assert edge_index.dtype == np.int64
    assert _digest(edge_index) == digest


def test_paper_edge_index_matches_golden() -> None:
    spec = _spec()
    paper = spec["paper"]
    if not isinstance(paper, dict):
        raise TypeError("paper fixture entry must be an object")
    rows, columns, digest = _locked("paper")
    config = BridGConfig(
        mandatory=int(paper["mandatory"]),
        triangulation=int(paper["triangulation"]),
    )
    edge_index = build_brid_g(_features(spec), config, return_networkx=False)
    assert edge_index.shape == (rows, columns)
    assert edge_index.dtype == np.int64
    assert _digest(edge_index) == digest


def test_column_swap_changes_golden_digest() -> None:
    edge_index = build_brid_g(_features(_spec()), return_networkx=False)
    assert edge_index.shape[1] >= 2
    swapped = edge_index.copy()
    swapped[:, [0, 1]] = swapped[:, [1, 0]]
    assert _digest(edge_index) != _digest(swapped)

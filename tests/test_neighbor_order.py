"""Opt-in neighbor order and influence matrix for ``build_brid_g``."""

from __future__ import annotations

import numpy as np
import pytest

from bridg import BridGConfig, build_brid_g
from bridg.ranking import (
    compute_distance_and_influence,
    knn_rankings,
    maybe_normalize_l2,
)


def test_default_arguments_keep_the_same_edge_index():
    rng = np.random.default_rng(0)
    features = rng.normal(size=(12, 4))
    config = BridGConfig(k=5, mandatory=2, triangulation=2)
    plain = build_brid_g(features, config, return_networkx=False)
    explicit = build_brid_g(
        features,
        config,
        return_networkx=False,
        neighbor_order=None,
        influence_matrix=None,
    )
    assert np.array_equal(plain, explicit)
    ranked = maybe_normalize_l2(features, config.normalize_l2)
    dist, influence = compute_distance_and_influence(
        ranked, metric=config.distance_metric, minkowski_p=config.minkowski_p
    )
    knn = knn_rankings(dist, config.k)
    replayed = build_brid_g(
        features,
        config,
        return_networkx=False,
        neighbor_order=knn,
        influence_matrix=influence,
    )
    assert np.array_equal(plain, replayed)


def test_neighbor_order_replaces_the_distance_knn():
    features = np.eye(6, dtype=np.float64)
    config = BridGConfig(k=2, mandatory=2, triangulation=None, normalize_l2=False)
    order = np.array(
        [
            [4, 5],
            [4, 5],
            [4, 5],
            [4, 5],
            [0, 1],
            [0, 1],
        ],
        dtype=np.int64,
    )
    _index, graph = build_brid_g(features, config, neighbor_order=order)
    expected = {
        frozenset((query, int(neighbor)))
        for query, row in enumerate(order)
        for neighbor in row
    }
    assert {frozenset(edge) for edge in graph.edges()} == expected
    _default_index, default_graph = build_brid_g(features, config)
    assert {frozenset(edge) for edge in default_graph.edges()} != expected


def test_asymmetric_influence_changes_the_edges():
    features = np.eye(3, dtype=np.float64)
    config = BridGConfig(
        k=2,
        mandatory=None,
        triangulation=None,
        rbo_threshold=None,
        reciprocal=False,
        normalize_l2=False,
    )
    order = np.array([[1, 2], [0, 2], [0, 1]], dtype=np.int64)
    influence = np.array(
        [
            [0.0, 10.0, 10.0],
            [1.0, 0.0, 3.0],
            [1.0, 3.0, 0.0],
        ],
        dtype=np.float64,
    )
    _forward, forward = build_brid_g(
        features, config, neighbor_order=order, influence_matrix=influence
    )
    _transposed, transposed = build_brid_g(
        features,
        config,
        neighbor_order=order,
        influence_matrix=influence.T,
    )
    assert {frozenset(edge) for edge in forward.edges()} != {
        frozenset(edge) for edge in transposed.edges()
    }


@pytest.mark.parametrize(
    ("order", "message"),
    [
        (np.array([[1, 1], [0, 2], [0, 1]]), "repeats"),
        (np.array([[0, 1], [0, 2], [0, 1]]), "own neighbor"),
        (np.array([[1, 2, 0], [0, 2, 1], [0, 1, 2]]), "shape"),
        (np.array([[1.5, 2.0], [0.0, 2.0], [0.0, 1.0]]), "integer"),
    ],
)
def test_invalid_neighbor_order_is_an_error(order: np.ndarray, message: str) -> None:
    features = np.eye(3, dtype=np.float64)
    config = BridGConfig(k=2, normalize_l2=False)
    with pytest.raises(ValueError, match=message):
        build_brid_g(features, config, neighbor_order=order)


def test_invalid_influence_matrix_is_an_error() -> None:
    features = np.eye(3, dtype=np.float64)
    config = BridGConfig(k=2, normalize_l2=False)
    broken = np.eye(3)
    broken[0, 1] = np.inf
    with pytest.raises(ValueError, match="finite"):
        build_brid_g(features, config, influence_matrix=broken)
    with pytest.raises(ValueError, match="shape"):
        build_brid_g(features, config, influence_matrix=np.eye(2))


def test_small_graph_neighbor_order_uses_effective_k() -> None:
    rng = np.random.default_rng(1)
    features = rng.normal(size=(5, 3))
    config = BridGConfig(k=40, normalize_l2=False)
    ranked = maybe_normalize_l2(features, False)
    dist, _influence = compute_distance_and_influence(ranked)
    knn = knn_rankings(dist, config.k)
    assert knn.shape == (5, 4)
    build_brid_g(features, config, neighbor_order=knn, return_networkx=False)
    with pytest.raises(ValueError, match="shape"):
        build_brid_g(
            features,
            config,
            neighbor_order=np.zeros((5, 40), dtype=np.int64),
            return_networkx=False,
        )

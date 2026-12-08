"""Orchestrate the BRID-G pipeline from a feature matrix."""

from __future__ import annotations

__all__ = [
    "EDGE_ORIGINS",
    "ORIGIN_INFLUENCE",
    "ORIGIN_MANDATORY",
    "ORIGIN_TRIANGULATION",
    "STAGE_TIMINGS",
    "EdgeTrace",
    "build_brid_g",
    "partition_undirected",
]

from dataclasses import dataclass
from time import perf_counter
from typing import Literal, overload

import networkx as nx
import numpy as np

from .config import BridGConfig
from .io import assemble_graph
from .ranking import (
    compute_distance_and_influence,
    knn_rankings,
    maybe_normalize_l2,
)
from .similarity import get_set_similarity_fn, get_similarity_fn
from .stages import (
    ORIGIN_INFLUENCE,
    add_mandatory,
    influence_select,
    make_edge_filter,
    select_anchors,
    triangulate,
)

ORIGIN_MANDATORY = "mandatory"
ORIGIN_TRIANGULATION = "triangulation"
STAGE_TIMINGS: tuple[str, ...] = (
    "distance_ranking",
    "anchors",
    "influence",
    "triangulation",
    "mandatory",
    "assembly",
)
EDGE_ORIGINS: tuple[str, ...] = (
    ORIGIN_INFLUENCE,
    ORIGIN_MANDATORY,
    ORIGIN_TRIANGULATION,
)


@dataclass(frozen=True)
class EdgeTrace:
    """Origin of each column of the raw directed ``edge_index``.

    ``origin[i]`` labels column ``i``. The label is ``influence``,
    ``mandatory``, or ``triangulation``.
    """

    origin: tuple[str, ...]


def partition_undirected(
    edge_index: np.ndarray,
    trace: EdgeTrace,
) -> dict[str, int]:
    """Count each undirected edge once, under an exclusive origin.

    Influence wins over mandatory, and mandatory wins over triangulation,
    when several directed copies created the same undirected edge. The
    three counts sum to the number of undirected edges. A label that does
    not cover every column, an unknown label, or a self-loop is an error.
    """
    columns = np.asarray(edge_index)
    if columns.ndim != 2 or columns.shape[0] != 2:
        raise ValueError(f"edge_index must have shape (2, E); got {columns.shape}")
    n_columns = int(columns.shape[1])
    if len(trace.origin) != n_columns:
        raise ValueError(
            f"trace has {len(trace.origin)} labels for {n_columns} directed edges"
        )

    labels_by_edge: dict[frozenset[int], set[str]] = {}
    for column, label in enumerate(trace.origin):
        if label not in EDGE_ORIGINS:
            raise ValueError(f"unknown edge origin: {label!r}")
        left = int(columns[0, column])
        right = int(columns[1, column])
        if left == right:
            raise ValueError(f"trace edge is a self-loop at node {left}")
        labels_by_edge.setdefault(frozenset((left, right)), set()).add(label)

    counts = {name: 0 for name in EDGE_ORIGINS}
    for labels in labels_by_edge.values():
        for name in EDGE_ORIGINS:
            if name in labels:
                counts[name] += 1
                break
        else:
            raise ValueError("undirected edge has no known origin")
    if sum(counts.values()) != len(labels_by_edge):
        raise ValueError(
            f"provenance covers {sum(counts.values())} undirected edges, "
            f"edge_index has {len(labels_by_edge)}"
        )
    return counts


@overload
def build_brid_g(
    features: np.ndarray,
    config: BridGConfig | None = None,
    *,
    return_networkx: Literal[True] = True,
    trace: Literal[False] = False,
    timings: dict[str, float] | None = None,
    neighbor_order: np.ndarray | None = None,
    influence_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, nx.Graph]: ...


@overload
def build_brid_g(
    features: np.ndarray,
    config: BridGConfig | None = None,
    *,
    return_networkx: Literal[False],
    trace: Literal[False] = False,
    timings: dict[str, float] | None = None,
    neighbor_order: np.ndarray | None = None,
    influence_matrix: np.ndarray | None = None,
) -> np.ndarray: ...


@overload
def build_brid_g(
    features: np.ndarray,
    config: BridGConfig | None = None,
    *,
    return_networkx: Literal[True] = True,
    trace: Literal[True],
    timings: dict[str, float] | None = None,
    neighbor_order: np.ndarray | None = None,
    influence_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, nx.Graph, EdgeTrace]: ...


@overload
def build_brid_g(
    features: np.ndarray,
    config: BridGConfig | None = None,
    *,
    return_networkx: Literal[False],
    trace: Literal[True],
    timings: dict[str, float] | None = None,
    neighbor_order: np.ndarray | None = None,
    influence_matrix: np.ndarray | None = None,
) -> tuple[np.ndarray, EdgeTrace]: ...


def build_brid_g(
    features: np.ndarray,
    config: BridGConfig | None = None,
    *,
    return_networkx: bool = True,
    trace: bool = False,
    timings: dict[str, float] | None = None,
    neighbor_order: np.ndarray | None = None,
    influence_matrix: np.ndarray | None = None,
) -> (
    np.ndarray
    | tuple[np.ndarray, nx.Graph]
    | tuple[np.ndarray, EdgeTrace]
    | tuple[np.ndarray, nx.Graph, EdgeTrace]
):
    """Build an undirected BRID-G graph from a feature matrix.

    Pipeline (canonical executed order):

    1. Optional L2 normalization **for ranking only**
    2. Pairwise distances + influence; top-``k`` rankings (self excluded)
    3. Choose dominance anchors, then influence / dominance selection;
       materialize edges if reciprocal ∧ RBO
    4. Triangulation among the first ``t`` accepted neighbors (still filtered)
    5. Mandatory top-``m`` edges **without** filtering
    6. Assemble the raw directed edge list (both directions and duplicate
       pairs kept) and, when requested, the undirected NetworkX graph

    Parameters
    ----------
    features :
        Feature matrix of shape ``(N, D)``.
    config :
        Hyperparameters. Defaults to a new :class:`BridGConfig`, which
        leaves triangulation and mandatory edges off.
    return_networkx :
        If True (default), also return a :class:`networkx.Graph`.
    trace :
        When True, also return an :class:`EdgeTrace` with one origin label
        per column of the raw directed ``edge_index``. Default False. The
        ``edge_index`` is the same sequence produced with ``trace`` left off.
    timings :
        Optional dict, default None. When given, it is cleared and filled
        with wall-clock seconds for every key of ``STAGE_TIMINGS``. The RBO
        filter runs lazily, so its cost lands in ``influence`` and
        ``triangulation``. The graph is the same with or without it.
    neighbor_order :
        Optional integer array of shape ``(N, k_eff)`` with
        ``k_eff = min(k, N - 1)``. Each row lists distinct neighbor ids and
        does not include the query. When given, it replaces the distance
        top-``k`` list used for anchors, the structural filter, and mandatory
        edges. Default ``None`` keeps that distance list.
    influence_matrix :
        Optional finite array of shape ``(N, N)``. When given, bilateral
        dominance reads this matrix, which may be asymmetric. Default
        ``None`` keeps the influence of the configured distance. Neither
        argument, left at ``None``, changes the ``edge_index``.

    Returns
    -------
    edge_index :
        ``np.ndarray`` of shape ``(2, E)`` and dtype ``int64``. Raw directed
        list: ``(u, v)`` and ``(v, u)`` may both appear, and duplicates are
        kept. The undirected set ``{frozenset((u, v))}`` equals ``G.edges``.
    G :
        Undirected NetworkX graph (only if ``return_networkx`` is True).
    trace_result :
        :class:`EdgeTrace` (only if ``trace`` is True), aligned with the
        columns of ``edge_index``.

    Notes
    -----
    L2 normalization, when enabled, is applied only inside this function for
    distance / ranking. Pass the original ``features`` to any downstream
    classifier.
    """
    if config is None:
        config = BridGConfig()

    features = np.asarray(features, dtype=np.float64)
    if features.ndim != 2:
        raise ValueError(
            f"features must be a 2D array (N, D); got shape {features.shape}"
        )

    num_nodes = features.shape[0]
    if num_nodes < 2:
        raise ValueError("At least 2 samples are required.")
    if not np.isfinite(features).all():
        raise ValueError("features must contain only finite values (no NaN/Inf)")

    measure = timings is not None
    spent = dict.fromkeys(STAGE_TIMINGS, 0.0)
    mark = perf_counter() if measure else 0.0
    ranked = maybe_normalize_l2(features, config.normalize_l2)
    dist_matrix, influence = compute_distance_and_influence(
        ranked,
        metric=config.distance_metric,
        minkowski_p=config.minkowski_p,
    )
    if neighbor_order is None:
        knn = knn_rankings(dist_matrix, config.k)
        rank_lists = [knn[i].tolist() for i in range(num_nodes)]
        # Effective k used for RBO depth (may be < config.k when N is small).
        top_k = knn.shape[1]
    else:
        rank_lists, top_k = _validated_neighbor_order(
            neighbor_order, num_nodes, config.k
        )
    if influence_matrix is not None:
        influence = _validated_influence(influence_matrix, num_nodes)
    rank_sets = [set(lst) for lst in rank_lists]
    if measure:
        mark = _lap(spent, "distance_ranking", mark)

    sim_fn = get_similarity_fn(config.similarity, rbo_p=config.rbo_p)
    set_sim_fn = get_set_similarity_fn(config.similarity, rbo_p=config.rbo_p)
    rng = np.random.default_rng(config.anchor_seed)
    edge_filter = make_edge_filter(
        rank_lists,
        rank_sets,
        top_k,
        reciprocal=config.reciprocal,
        rbo_threshold=config.rbo_threshold,
        sim_fn=sim_fn,
    )

    edge_list: list[list[int]] = []
    origins: list[str] = []
    for query in range(num_nodes):
        neighbors = rank_lists[query]

        anchors = select_anchors(
            query,
            neighbors,
            rank_lists,
            top_k,
            mode=config.anchor_selection,
            sim_fn=sim_fn,
            set_sim_fn=set_sim_fn,
            probability=config.anchor_probability,
            rng=rng,
        )
        if measure:
            mark = _lap(spent, "anchors", mark)
        if trace:
            accepted, accepted_set, infl_edges, infl_origins = influence_select(
                query,
                neighbors,
                influence,
                edge_filter,
                anchors=anchors,
                trace=True,
            )
        else:
            accepted, accepted_set, infl_edges = influence_select(
                query, neighbors, influence, edge_filter, anchors=anchors
            )
            infl_origins = []
        if measure:
            mark = _lap(spent, "influence", mark)
        tri_edges = triangulate(accepted, config.triangulation, edge_filter)
        if measure:
            mark = _lap(spent, "triangulation", mark)
        _, mand_edges = add_mandatory(query, neighbors, config.mandatory, accepted_set)
        if measure:
            mark = _lap(spent, "mandatory", mark)
        edge_list.extend(infl_edges)
        edge_list.extend(tri_edges)
        edge_list.extend(mand_edges)
        if trace:
            origins.extend(infl_origins)
            origins.extend([ORIGIN_TRIANGULATION] * len(tri_edges))
            origins.extend([ORIGIN_MANDATORY] * len(mand_edges))

    assembled = assemble_graph(edge_list, num_nodes, return_networkx=return_networkx)
    if timings is not None:
        _lap(spent, "assembly", mark)
        timings.clear()
        timings.update(spent)
    if not trace:
        return assembled
    if len(origins) != len(edge_list):
        raise ValueError(
            f"trace has {len(origins)} labels for {len(edge_list)} directed edges"
        )
    traced = EdgeTrace(origin=tuple(origins))
    if return_networkx:
        if not isinstance(assembled, tuple):
            raise TypeError("assemble_graph did not return a graph")
        edge_index, graph = assembled
        return edge_index, graph, traced
    if isinstance(assembled, tuple):
        raise TypeError("assemble_graph returned a graph without being asked")
    return assembled, traced


def _validated_neighbor_order(
    order: np.ndarray,
    num_nodes: int,
    k: int,
) -> tuple[list[list[int]], int]:
    """Return rank lists of shape ``(N, min(k, N - 1))`` with the query excluded."""
    array = np.asarray(order)
    k_eff = min(k, num_nodes - 1)
    if array.ndim != 2 or array.shape != (num_nodes, k_eff):
        raise ValueError(
            f"neighbor_order must have shape {(num_nodes, k_eff)}; got {array.shape}"
        )
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("neighbor_order must be an integer array")
    rows: list[list[int]] = []
    for query in range(num_nodes):
        row = array[query]
        if np.any(row < 0) or np.any(row >= num_nodes):
            raise ValueError(f"query {query} has a neighbor outside 0..{num_nodes - 1}")
        ids = [int(item) for item in row]
        if len(set(ids)) != len(ids):
            raise ValueError(f"query {query} repeats a neighbor")
        if query in ids:
            raise ValueError(f"query {query} is listed as its own neighbor")
        rows.append(ids)
    return rows, k_eff


def _validated_influence(matrix: np.ndarray, num_nodes: int) -> np.ndarray:
    """Return a finite ``(N, N)`` dominance matrix. Asymmetry is kept."""
    array = np.asarray(matrix)
    if array.ndim != 2 or array.shape != (num_nodes, num_nodes):
        raise ValueError(
            f"influence_matrix must have shape {(num_nodes, num_nodes)}; "
            f"got {array.shape}"
        )
    if array.dtype == np.bool_ or not np.issubdtype(array.dtype, np.number):
        raise ValueError("influence_matrix must be numeric")
    cast = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(cast).all():
        raise ValueError("influence_matrix must contain only finite values")
    return cast


def _lap(spent: dict[str, float], stage: str, mark: float) -> float:
    now = perf_counter()
    spent[stage] += now - mark
    return now

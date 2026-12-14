"""Interaction topologies.

Adjacency convention (used everywhere in the code base and in every persisted record):

    A[i, j] = 1  <=>  agent i RECEIVES information from agent j.

For undirected graphs A is symmetric. Self-loops are not allowed (an agent always sees its
own previous answer separately from its peers).
"""

from __future__ import annotations

from typing import Any

import networkx as nx
import numpy as np

from project_c.schemas.config import TopologyConfig

TOPOLOGY_TYPES: list[dict[str, Any]] = [
    {
        "type": "ring",
        "label": "Ring",
        "description": "Each agent receives from its two adjacent agents (undirected) or from its "
        "predecessor only (directed).",
        "supports_directed": True,
        "params": [],
    },
    {
        "type": "fully_connected",
        "label": "Fully connected",
        "description": "Every agent receives from every other agent.",
        "supports_directed": False,
        "params": [],
    },
    {
        "type": "custom",
        "label": "Custom adjacency",
        "description": "User-supplied binary matrix with A[i][j]=1 meaning i receives from j.",
        "supports_directed": True,
        "params": ["adjacency"],
    },
]


def ring(n: int, directed: bool = False) -> np.ndarray:
    A = np.zeros((n, n), dtype=int)
    for i in range(n):
        A[i, (i - 1) % n] = 1  # i receives from its predecessor
        if not directed:
            A[i, (i + 1) % n] = 1
    np.fill_diagonal(A, 0)
    return A


def fully_connected(n: int) -> np.ndarray:
    A = np.ones((n, n), dtype=int)
    np.fill_diagonal(A, 0)
    return A


def custom(matrix: list[list[int]], directed: bool) -> np.ndarray:
    A = np.array(matrix, dtype=int)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("adjacency matrix must be square")
    if not np.isin(A, (0, 1)).all():
        raise ValueError("adjacency matrix must be binary (0/1)")
    if np.trace(A) != 0:
        raise ValueError("adjacency matrix must have a zero diagonal (no self-loops)")
    if not directed and not np.array_equal(A, A.T):
        raise ValueError("undirected topology requires a symmetric adjacency matrix")
    return A


def build_adjacency(cfg: TopologyConfig, n: int) -> np.ndarray:
    if n < 1:
        raise ValueError("population must contain at least one agent")
    if cfg.type == "ring":
        return ring(n, cfg.directed)
    if cfg.type == "fully_connected":
        return fully_connected(n)
    if cfg.type == "custom":
        assert cfg.adjacency is not None
        return custom(cfg.adjacency, cfg.directed)
    raise ValueError(f"unknown topology type: {cfg.type}")


def in_neighbours(A: np.ndarray, i: int) -> list[int]:
    """Indices j such that agent i receives information from agent j (ascending order)."""
    return [int(j) for j in np.flatnonzero(A[i]) if j != i]


def diagnostics(A: np.ndarray, directed: bool) -> dict[str, Any]:
    """Structural graph properties (not empirical influence)."""
    n = A.shape[0]
    in_deg = A.sum(axis=1)
    out_deg = A.sum(axis=0)
    G = nx.from_numpy_array(A.T, create_using=nx.DiGraph)  # edge j -> i: j informs i
    undirected = G.to_undirected()
    degrees = in_deg  # in-degree; equals degree for undirected graphs
    dist: dict[str, int] = {}
    for d in degrees.tolist():
        dist[str(d)] = dist.get(str(d), 0) + 1
    out: dict[str, Any] = {
        "n_nodes": n,
        "n_edges": int(A.sum() if directed else A.sum() // 2),
        "directed": directed,
        "mean_degree": float(degrees.mean()) if n else 0.0,
        "mean_out_degree": float(out_deg.mean()) if n else 0.0,
        "degree_distribution": dist,
        "clustering_coefficient": float(nx.average_clustering(undirected)) if n else 0.0,
        "clustering_note": "computed on the undirected projection",
        "connected_components": nx.number_connected_components(undirected),
        "strongly_connected_components": nx.number_strongly_connected_components(G)
        if directed
        else None,
        "spectral_radius": float(np.max(np.abs(np.linalg.eigvals(A)))) if n else 0.0,
        "adjacency_eigenvalues": None,
        "laplacian_eigenvalues": None,
        "algebraic_connectivity": None,
    }
    if not directed and n:
        out["adjacency_eigenvalues"] = sorted(np.linalg.eigvalsh(A).tolist(), reverse=True)
        lap = np.diag(A.sum(axis=1)) - A
        lap_eigs = np.linalg.eigvalsh(lap)
        out["laplacian_eigenvalues"] = sorted(lap_eigs.tolist())
        out["algebraic_connectivity"] = float(lap_eigs[1]) if n > 1 else 0.0
    return out

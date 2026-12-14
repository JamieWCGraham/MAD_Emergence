import numpy as np
import pytest

from project_c.schemas.config import TopologyConfig
from project_c.topology import build_adjacency, diagnostics, in_neighbours


def test_ring_undirected_is_symmetric_with_two_neighbours():
    A = build_adjacency(TopologyConfig(type="ring"), 5)
    assert (A == A.T).all()
    assert (A.sum(axis=1) == 2).all()
    assert in_neighbours(A, 0) == [1, 4]


def test_directed_ring_convention_receives_from_predecessor():
    A = build_adjacency(TopologyConfig(type="ring", directed=True), 4)
    # A[i, j] = 1  <=>  i receives from j: agent 2 receives from agent 1 only.
    assert in_neighbours(A, 2) == [1]
    assert A[2, 1] == 1 and A[1, 2] == 0


def test_fully_connected_has_no_self_loops():
    A = build_adjacency(TopologyConfig(type="fully_connected"), 4)
    assert np.trace(A) == 0
    assert A.sum() == 12
    assert in_neighbours(A, 1) == [0, 2, 3]


def test_custom_adjacency_row_means_receives_from_column():
    cfg = TopologyConfig(type="custom", directed=True, adjacency=[[0, 1, 0], [0, 0, 0], [1, 1, 0]])
    A = build_adjacency(cfg, 3)
    assert in_neighbours(A, 0) == [1]  # agent 0 receives from agent 1
    assert in_neighbours(A, 1) == []
    assert in_neighbours(A, 2) == [0, 1]


@pytest.mark.parametrize(
    "matrix,directed",
    [
        ([[0, 1], [0, 0]], False),  # asymmetric but undirected
        ([[1, 0], [0, 0]], True),  # self loop
        ([[0, 2], [0, 0]], True),  # not binary
    ],
)
def test_invalid_custom_adjacency_rejected(matrix, directed):
    with pytest.raises(ValueError):
        build_adjacency(TopologyConfig(type="custom", directed=directed, adjacency=matrix), 2)


def test_diagnostics_known_spectra():
    ring4 = build_adjacency(TopologyConfig(type="ring"), 4)
    d = diagnostics(ring4, directed=False)
    assert d["n_nodes"] == 4 and d["n_edges"] == 4 and d["mean_degree"] == 2
    assert d["spectral_radius"] == pytest.approx(2)
    assert d["laplacian_eigenvalues"] == pytest.approx([0, 2, 2, 4])
    assert d["algebraic_connectivity"] == pytest.approx(2)
    assert d["connected_components"] == 1

    complete = build_adjacency(TopologyConfig(type="fully_connected"), 4)
    d = diagnostics(complete, directed=False)
    assert d["clustering_coefficient"] == pytest.approx(1)
    assert d["algebraic_connectivity"] == pytest.approx(4)
    assert d["degree_distribution"] == {"3": 4}

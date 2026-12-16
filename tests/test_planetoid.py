import pickle
from collections import defaultdict

import pytest

from igat_lp.planetoid import graph_edges


def test_physical_edge_identity(tmp_path):
    path = tmp_path / "tiny.graph"
    path.write_bytes(pickle.dumps(defaultdict(list, {0: [1, 1], 1: [0, 1, 2]}), protocol=2))
    assert graph_edges(path) == [(0, 1), (1, 2)]
    path.write_bytes(pickle.dumps({0: ["bad"]}))
    with pytest.raises(ValueError):
        graph_edges(path)

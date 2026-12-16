from unittest.mock import patch

import pytest
import torch

from igat_lp.experiment import fit, split_edges
from igat_lp.model import IGAT

EDGES = [(i, (i + k) % 15) for i in range(15) for k in (1, 2)]


def undirected(x):
    return {tuple(sorted(edge)) for edge in x.T.tolist()}


def test_no_reverse_edge_leakage():
    _, support, (train, nt), (test, ne) = split_edges(EDGES, 7)
    groups = list(map(undirected, [support, train, test, nt, ne]))
    assert sum(map(len, groups)) == len(set.union(*groups))
    assert len(groups[0]) + len(groups[1]) + len(groups[2]) == len(EDGES)


def test_structure_only_and_fresh_selection():
    labels, support, *_ = split_edges(EDGES, 7)
    model = IGAT(1, 8, 0.1, 0.2).eval()
    layer = model.gat_layer1
    with (
        torch.no_grad(),
        patch.object(layer, "_compute_similarities", wraps=layer._compute_similarities) as calls,
    ):
        a, weights, picked = model.encode(torch.ones(len(labels), 1), support)
        b, *_ = model.encode(torch.randn(len(labels), 3), support)
        torch.testing.assert_close(a, b)
        assert calls.call_count == 2
        for i, indices in picked.items():
            assert len(indices) == weights[i].numel()
            assert weights[i].sum().item() == pytest.approx(1.0)


def test_training_smoke():
    report = fit(EDGES, epochs=2)
    assert report["test_pairs"] == 12
    assert 0 <= report["test_roc_auc"] <= 1


def test_reject_complete_graph():
    with pytest.raises(ValueError):
        split_edges([(i, j) for i in range(5) for j in range(i)], 7)


def test_perturbations_use_same_example_and_model():
    report = fit(EDGES, epochs=1, ablate=True)
    assert report["edge_sensitivity"]
    for node, entry in report["edge_sensitivity"].items():
        assert node in report["example_edge"]
        assert entry["neighbor"] in report["last_layer_attention"][node]
        assert entry["incident_edges"] >= 1
        assert -2.00001 <= entry["top_score_drop"] <= 2.00001
        assert -2.00001 <= entry["uniform_mean_drop"] <= 2.00001

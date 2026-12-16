"""A small, leakage-controlled structural link prediction experiment."""

import random
from itertools import combinations

import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .model import IGAT


def split_edges(pairs, seed):
    """Make undirected, disjoint support/train/test sets with matched negatives."""
    pairs = [(str(a).strip(), str(b).strip()) for a, b in pairs]
    if any(not a or not b or a == b for a, b in pairs):
        raise ValueError("Edges must connect two distinct, non-empty labels")
    labels = sorted({v for pair in pairs for v in pair})
    ids = {v: i for i, v in enumerate(labels)}
    edges = sorted({tuple(sorted((ids[a], ids[b]))) for a, b in pairs})
    if len(edges) < 5:
        raise ValueError("Provide at least five distinct undirected edges")
    rng = random.Random(seed)
    rng.shuffle(edges)
    n = len(labels)
    count = max(1, len(edges) // 5)
    available = n * (n - 1) // 2 - len(edges)
    if available < 2 * count:
        raise ValueError("Insufficient non-edges for disjoint negatives")
    observed = set(edges)
    if available < n * (n - 1) // 4:
        negatives = rng.sample(
            [pair for pair in combinations(range(n), 2) if pair not in observed], 2 * count
        )
    else:
        selected = set()
        while len(selected) < 2 * count:
            pair = tuple(sorted(rng.sample(range(n), 2)))
            if pair not in observed:
                selected.add(pair)
        negatives = sorted(selected)
        rng.shuffle(negatives)

    def index(edges):
        return torch.tensor(edges, dtype=torch.long).T.contiguous()

    support = index(edges[2 * count :])
    return (
        labels,
        torch.cat([support, support.flip(0)], 1),
        (index(edges[:count]), index(negatives[:count])),
        (index(edges[count : 2 * count]), index(negatives[count:])),
    )


@torch.no_grad()
def edge_sensitivity(model, x, support, query, labels, weights, selected, base_score):
    """Remove a top-attended support edge and compare against same-endpoint removals."""
    result = {}
    for endpoint in query[:, 0].tolist():
        neighbors = selected.get(endpoint, [])
        if not neighbors:
            continue
        key = neighbors[int(torch.argmax(weights[endpoint]))]
        # Average over all incident edges for an exact uniform-removal reference.
        candidates = support[1, support[0] == endpoint].tolist()
        drops = {}
        for other in candidates:
            excluded = ((support[0] == endpoint) & (support[1] == other)) | (
                (support[1] == endpoint) & (support[0] == other)
            )
            encoded, _, _ = model.encode(x, support[:, ~excluded])
            reduced = model.decode(encoded, query, query[:, :0]).item()
            drops[other] = base_score - reduced
        result[labels[endpoint]] = {
            "neighbor": labels[key],
            "incident_edges": len(candidates),
            "top_score_drop": drops[key],
            "uniform_mean_drop": sum(drops.values()) / len(drops),
        }
    return result


def fit(pairs, epochs=10, seed=42, ablate=False):
    if epochs < 1:
        raise ValueError("epochs must be positive")
    labels, support, train, test = split_edges(pairs, seed)
    torch.manual_seed(seed)
    x = torch.zeros(len(labels), 1)
    model = IGAT(1, 16, 0.1, 0.2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)

    def targets(pos, neg):
        return torch.cat([torch.ones(pos.size(1)), torch.zeros(neg.size(1))])

    for _ in range(epochs):
        model.train()
        optimizer.zero_grad()
        z, _, _ = model.encode(x, support)
        loss = F.binary_cross_entropy_with_logits(model.decode(z, *train), targets(*train))
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        z, weights, selected = model.encode(x, support, explain=True)
        scores = model.decode(z, *test)
        auc = roc_auc_score(targets(*test).numpy(), scores.numpy())
        pair = test[0][:, 0].tolist()
        explanation = {}
        for node in pair:
            explanation[labels[node]] = {
                labels[j]: float(w) for j, w in zip(selected.get(node, []), weights[node])
            }
        report = {
            "nodes": len(labels),
            "test_pairs": scores.numel(),
            "test_roc_auc": float(auc),
            "example_edge": [labels[i] for i in pair],
            "cosine_score": float(scores[0]),
            "last_layer_attention": explanation,
        }
        if ablate:
            report["edge_sensitivity"] = edge_sensitivity(
                model, x, support, test[0][:, :1], labels, weights, selected, float(scores[0])
            )
        return report

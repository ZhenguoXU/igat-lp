"""Evaluate a trusted, separately held IGAT checkpoint under the revision split."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.nn import functional as F

from .model import IGAT
from .planetoid import graph_edges
from .research import check_equal, digest, seed_all


def planetoid_order(edges):
    # Match torch_geometric.io.planetoid.edge_index_from_dict(sort_by_row=False).
    return sorted(edges + [(v, u) for u, v in edges], key=lambda e: (e[1], e[0]))


@torch.no_grad()
def replay(path, checkpoint, seed=46, trials=5):
    import torch_geometric
    from torch_geometric.data import Data
    from torch_geometric.transforms import RandomLinkSplit

    torch.set_num_threads(1)
    if trials < 1:
        raise ValueError("Positive trial count required")
    edges = graph_edges(path)
    n = 1 + max(max(e) for e in edges)
    if n != 2708 or len(edges) != 5278:
        raise ValueError("Expected Planetoid Cora")
    seed_all(seed)
    undirected = planetoid_order(edges)
    data = Data(x=torch.zeros(n, 1), edge_index=torch.tensor(undirected).T.contiguous())
    _, _, test = RandomLinkSplit(
        is_undirected=True,
        add_negative_train_samples=True,
        split_labels=True,
        num_val=0.1,
        num_test=0.1,
    )(data)
    m = IGAT(1, 32, 0.2, 0.2)
    m.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    m.eval()
    g = test.edge_index
    pos, neg = test.pos_edge_label_index, test.neg_edge_label_index
    known = {tuple(sorted(e)) for e in g.T.tolist()}
    if any(tuple(sorted(e)) in known for e in pos.T.tolist()):
        raise ValueError("Test overlap")
    y = np.r_[np.ones(pos.size(1)), np.zeros(neg.size(1))]
    x = m.log_layer(test.x, g)
    h = m.gat_layer1(x, g, temperature=0.5)[0]
    layer = m.gat_layer2
    z, w, s = layer(h, g, temperature=0.5)
    q = h @ layer.W_node

    def auc(emb):
        return float(roc_auc_score(y, m.decode(emb, pos, neg).sigmoid().numpy()))

    base = auc(z)
    nodes = sorted(set(torch.cat([pos, neg], 1).flatten().tolist()))
    ranked = {
        v: [s[v][k] for k in w[v].argsort(descending=True).tolist()]
        for v in nodes
        if len(s.get(v, [])) >= 2
    }

    def drop(rng=None):
        altered = z.clone()
        for v, order in ranked.items():
            remove = order[0] if rng is None else rng.choice(order[1:])
            ids = [u for u in s[v] if u != remove]
            nb = q[ids]
            logit = F.leaky_relu(torch.cat([q[v].expand_as(nb), nb], 1) @ layer.att.T, layer.alpha)
            pooled = (nb * (logit / 0.5).softmax(0)).sum(0)
            altered[v] = F.elu(
                layer.linear_transform(torch.cat([q[v], layer.beta * pooled])) + h[v]
            )
        return base - auc(altered)

    other = [drop(random.Random(seed + 1000 * (i + 1) + 137)) for i in range(trials)]
    return {
        "protocol": "revision-holdout",
        "seed": seed,
        "torch": str(torch.__version__),
        "pyg": torch_geometric.__version__,
        "input_sha256": digest(path),
        "weights_sha256": digest(checkpoint),
        "support": len(known),
        "positive": pos.size(1),
        "negative": neg.size(1),
        "endpoints": len(nodes),
        "eligible": len(ranked),
        "auc": base,
        "top_drop": drop(),
        "other_drop": float(np.mean(other)),
        "other_trials": other,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--reference",
        type=Path,
        help="Check matching weights, inputs, split sizes and numerical outputs",
    )
    a = p.parse_args()
    result = replay(a.input, a.checkpoint)
    if a.reference:
        ref = json.loads(a.reference.read_text(encoding="utf8"))
        for name in result:
            if name not in ("torch", "pyg"):
                check_equal(result[name], ref[name], name)
    print(json.dumps(result, indent=2))

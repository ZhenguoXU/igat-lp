"""Structure-only transductive training and final-layer masking on held-out edges."""

import copy
import hashlib
import math
import random
import sys

import networkx as nx
import numpy as np
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score
from torch import nn
from torch.nn import functional as F

from . import research, study
from .model import IGAT
from .planetoid import graph_edges

PROTOCOL = "cora-holdout-v1"
DEFAULTS = {"width": 32, "trials": 5, "patience": 10, "epochs": 200}


def arguments(p):
    for key in ("width", "trials", "patience"):
        p.add_argument("--" + key, type=int)


def pairs(edges):
    return torch.tensor(edges, dtype=torch.long).T.contiguous()


def negatives(n, exclude, k, rng):
    """Uniform sampling without replacement in the complement of ALL known positives."""
    size = n * (n - 1) // 2 - len(exclude)
    if k > size:
        raise ValueError("Too few distinct non-edges")
    if size <= k * 3:
        return rng.sample(
            [(u, v) for u in range(n) for v in range(u + 1, n) if (u, v) not in exclude], k
        )
    seen = set()
    while len(seen) < k:
        pair = tuple(sorted(rng.sample(range(n), 2)))
        if pair not in exclude:
            seen.add(pair)
    ordered = sorted(seen)
    rng.shuffle(ordered)
    return ordered


def prepare(path, c, seed):
    if min(c["trials"], c["patience"], c["width"]) < 1:
        raise ValueError("Invalid experiment configuration")
    raw = graph_edges(path) if path else sorted(nx.karate_club_graph().edges())
    nodes = sorted({u for e in raw for u in e})
    ix = {u: i for i, u in enumerate(nodes)}
    edges = sorted({tuple(sorted((ix[u], ix[v]))) for u, v in raw if u != v})
    n = len(ix)
    rng = random.Random(seed)
    rng.shuffle(edges)
    k = len(edges) // 10
    if k < 1:
        raise ValueError("Need at least 10 undirected edges")
    te, va, tr = edges[:k], edges[k : 2 * k], edges[2 * k :]
    reserved = negatives(n, set(edges), 2 * k, rng)
    blocked = set(edges + reserved)
    support = pairs(tr)
    graph = torch.cat([support, support.flip(0)], dim=1)
    adj = [[] for _ in nodes]
    for u, v in tr:
        adj[u].append(v)
        adj[v].append(u)
    width = max(map(len, adj))
    nb = torch.tensor([row + [n] * (width - len(row)) for row in adj])
    return dict(
        n=n,
        x=torch.zeros(n, 1),
        graph=graph,
        neighbors=nb,
        adj=[set(a) for a in adj],
        train=support,
        excluded=blocked,
        val=(pairs(va), pairs(reserved[:k])),
        test=(pairs(te), pairs(reserved[k:])),
        split_sha256=hashlib.sha256(pairs(edges + reserved).numpy().tobytes()).hexdigest(),
    )


def attend(layer, x, nb, temp, remove=None):
    """Batch the adaptive selection rule. Stable ties retain the original edge order."""
    h = layer.dropout(x @ layer.W_node)
    n = len(h)
    with torch.no_grad():
        valid = nb < n
        center, slot = valid.nonzero(as_tuple=True)
        hn = F.normalize(h.detach(), dim=1)
        sim = h.new_full(nb.shape, -torch.inf)
        sim[center, slot] = (hn[center] * hn[nb[center, slot]]).sum(1)
        val, order = sim.sort(dim=1, descending=True, stable=True)
        degree = valid.sum(1)
        total = sim.masked_fill(~valid, 0).sum(1)
        ratio = val.masked_fill(~torch.isfinite(val), 0).cumsum(1) / total.clamp_min(1e-12)[:, None]
        count = ((ratio <= 0.85) & torch.isfinite(val)).sum(1).clamp_min(2)
        count = torch.minimum(degree, torch.where(total > 0, count, 2))
        ordered = torch.where((total > 0)[:, None], nb.gather(1, order), nb)
        keep = torch.arange(nb.size(1))[None, :] < count[:, None]
        if remove is not None:
            keep &= ordered != remove[:, None]
        row, col = keep.nonzero(as_tuple=True)
        sender = ordered[row, col]
    logits = h.new_full(nb.shape, -torch.inf)
    logits[row, col] = (
        F.leaky_relu((torch.cat([h[row], h[sender]], 1) * layer.att).sum(1), layer.alpha) / temp
    )
    nonempty = keep.any(1)
    alpha = logits.masked_fill(~nonempty[:, None], 0).softmax(1) * keep
    agg = torch.zeros_like(h).index_add(0, row, h[sender] * alpha[row, col, None])
    out = layer.linear_transform(torch.cat([h, layer.beta * agg], 1))
    out = torch.where(nonempty[:, None], out, h)
    return F.elu(out + x), ordered, alpha


def encode(m, d, temp):
    x = m.log_layer(d["x"], d["graph"])
    h, _, _ = attend(m.gat_layer1, x, d["neighbors"], temp)
    z, selected, weights = attend(m.gat_layer2, h, d["neighbors"], temp)
    return z, h, selected, weights


class StructuralGCN(nn.Module):
    """Two graph convolutions, same degree / HITS inputs and cosine decoder."""

    def __init__(self, width):
        super().__init__()
        self.first = nn.Linear(2, width)
        self.last = nn.Linear(width, width)

    def forward(self, x, g):
        return g @ self.last(F.dropout(F.relu(g @ self.first(x)), 0.2, self.training))


def controls(m, d):
    e = d["graph"]
    idx = torch.arange(d["n"]).repeat(2, 1)
    edges = torch.cat([e, idx], 1)
    norm = torch.bincount(edges[0]).float().rsqrt()
    g = torch.sparse_coo_tensor(
        edges, norm[edges[0]] * norm[edges[1]], (len(norm), len(norm))
    ).coalesce()
    f = m.log_layer
    x = torch.cat([f.local_info_extractor(d["x"], e), f.global_info_extractor(d["x"], e)], 1)
    return (x - x.mean(0)) / x.std(0).clamp_min(1e-6), g


def score(z, e):
    return F.cosine_similarity(z[e[0]], z[e[1]], dim=1)


def networks(c):
    return IGAT(1, c["width"], 0.2, 0.2), StructuralGCN(c["width"])


def train(d, c, seed):
    model, base = networks(c)
    features, g = controls(model, d)
    states = {}
    history = {}
    for name, m in (("igat", model), ("gcn", base)):
        rng = random.Random(seed + 107)
        opt = torch.optim.Adam(m.parameters(), lr=0.001, weight_decay=5e-4)
        lr = torch.optim.lr_scheduler.CosineAnnealingLR(opt, c["epochs"], eta_min=1e-6)
        rows = []
        best = -1
        stale = 0
        for epoch in range(c["epochs"]):
            m.train()
            z = encode(m, d, 0.5)[0] if name == "igat" else m(features, g)
            # Symmetric cosine scores permit one copy per undirected pair.
            k = 2 * d["train"].size(1)
            budget = min(
                k * (3 if epoch > 10 else 1), d["n"] * (d["n"] - 1) // 2 - len(d["excluded"])
            )
            if budget < k:
                raise ValueError("Training requires two negatives per edge")
            candidates = pairs(negatives(d["n"], d["excluded"], budget, rng))
            if epoch > 10:
                with torch.no_grad():
                    hard = score(z, candidates).abs() < 0.5
                    candidates = candidates[
                        :, torch.cat([hard.nonzero().flatten(), (~hard).nonzero().flatten()])[:k]
                    ]
            group = d["train"], candidates
            logits = score(z, torch.cat(group, 1))
            loss = study.objective(m, logits, study.target(group), epoch)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 0.5, error_if_nonfinite=True)
            opt.step()
            lr.step()
            record = {"epoch": epoch + 1, "loss": loss.item()}
            rows.append(record)
            if epoch % 5 == 0 or epoch >= c["epochs"] - 10:
                m.eval()
                with torch.no_grad():
                    zz = encode(m, d, 0.3)[0] if name == "igat" else m(features, g)
                    val = score(zz, torch.cat(d["val"], 1))
                    p, r, _ = precision_recall_curve(study.target(d["val"]).numpy(), val.numpy())
                    f = float(np.max(2 * p * r / (p + r + 1e-12)))
                record["validation_f1"] = f
                if f > best:
                    states[name] = {"weights": copy.deepcopy(m.state_dict()), "epoch": epoch + 1}
                    best = f
                    stale = 0
                else:
                    stale += 1
                if stale >= c["patience"]:
                    break
        history[name] = rows
    return states, history


@torch.no_grad()
def evaluate(d, state, c, seed):
    m, b = networks(c)
    for name, model in (("igat", m), ("gcn", b)):
        model.load_state_dict(state[name]["weights"])
        model.eval()
    y = study.target(d["test"]).numpy()
    e = torch.cat(d["test"], 1)
    z, h, sel, w = encode(m, d, 0.3)
    raw = score(z, e).numpy()
    auc = float(roc_auc_score(y, raw))
    metrics = dict(
        roc_auc=auc,
        ap=float(average_precision_score(y, raw)),
        gcn_auc=float(roc_auc_score(y, score(b(*controls(m, d)), e).numpy())),
    )
    neighbors = d["adj"]
    common = [neighbors[u] & neighbors[v] for u, v in e.T.tolist()]
    for key, values in {
        "common_neighbors": [len(a) for a in common],
        "adamic_adar": [sum(1 / math.log(len(neighbors[t])) for t in sorted(a)) for a in common],
        "degree_product": [len(neighbors[u]) * len(neighbors[v]) for u, v in e.T.tolist()],
    }.items():
        metrics[key + "_auc"] = float(roc_auc_score(y, values))
    valid = w > 0
    ids = e.unique()
    eligible = ids[valid[ids].sum(1) >= 2]
    if not len(eligible):
        raise ValueError("No endpoints with two selected neighbors")
    top = w.argmax(1)
    rng = random.Random(seed + 88)

    def mask(other):
        remove = torch.full((d["n"],), -1)
        for u in eligible.tolist():
            j = int(top[u])
            if other:
                j = rng.choice([v for v in valid[u].nonzero().flatten().tolist() if v != j])
            remove[u] = sel[u, j]
        zz = attend(m.gat_layer2, h, d["neighbors"], 0.3, remove)[0]
        values = score(zz, e).numpy()
        return {
            "auc_drop": auc - float(roc_auc_score(y, values)),
            "score_change": float(np.mean(abs(raw - values))),
        }

    key = mask(False)
    random_trials = [mask(True) for _ in range(c["trials"])]
    for k in key:
        metrics["top_" + k] = key[k]
        metrics["other_" + k] = float(np.mean([t[k] for t in random_trials]))
    metrics["paired_drop_gap"] = metrics["top_auc_drop"] - metrics["other_auc_drop"]
    return dict(
        metrics=metrics,
        split_sha256=d["split_sha256"],
        nodes=d["n"],
        training_edges=d["train"].size(1),
        validation_edges=d["val"][0].size(1),
        test_edges=d["test"][0].size(1),
        endpoints=len(ids),
        eligible=len(eligible),
        controls=random_trials,
        selected_epoch={k: v["epoch"] for k, v in state.items()},
    )


if __name__ == "__main__":
    research.main(protocol=sys.modules[__name__])

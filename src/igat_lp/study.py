"""Disjoint link prediction and paired perturbations across the entire test set."""

import copy
import csv
import math
import random

import networkx as nx
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn import functional as F

from .experiment import split_edges
from .model import IGAT

DEFAULTS = {"width": 16, "trials": 5, "budget": 0.2, "format": "karate"}


def arguments(p):
    p.add_argument("--format", choices=["karate", "csv", "cora", "planetoid"])
    p.add_argument("--width", type=int)
    p.add_argument("--trials", type=int)
    p.add_argument("--budget", type=float)


def prepare(path, cfg, seed):
    if cfg["trials"] < 1 or not 0 < cfg["budget"] < 1 or cfg["width"] < 2:
        raise ValueError("Invalid study controls")
    if cfg["format"] == "planetoid":
        if not path:
            raise ValueError("Supply the trusted ind.cora.graph file")
        from .planetoid import graph_edges

        edges = graph_edges(path)
    elif path is not None:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            if cfg["format"] == "cora":
                edges = [tuple(l.split()) for l in stream if l.strip() and not l.startswith("#")]
                edges = [(a, b) for a, b in edges if a != b]
            else:
                edges = [(r["source"], r["target"]) for r in csv.DictReader(stream)]
    elif cfg["format"] == "karate":
        edges = nx.karate_club_graph().edges()
    else:
        raise ValueError("Supply --input")
    names, g, train, reserved = split_edges(edges, seed)
    m = reserved[0].size(1) // 2
    if not m:
        raise ValueError("At least ten different undirected links required")
    return dict(
        nodes=names,
        support=g,
        train=train,
        val=tuple(x[:, :m] for x in reserved),
        test=tuple(x[:, m:] for x in reserved),
        x=torch.zeros(len(names), 1),
    )


def build(cfg):
    return IGAT(1, cfg["width"], 0.1, 0.2)


def target(group):
    return torch.cat([torch.ones(group[0].size(1)), torch.zeros(group[1].size(1))])


def objective(model, logits, truth, epoch):
    # Original focal objective and moving cosine margins, bounded at their final values.
    p = logits.sigmoid()
    pt = torch.where(truth.bool(), p, 1 - p)
    alpha = torch.where(truth.bool(), 0.25, 0.75)
    focal = (
        alpha
        * (1 - pt).square()
        * F.binary_cross_entropy_with_logits(logits, truth, reduction="none")
    ).mean()
    shift = min(0.2, 0.002 * epoch)
    separation = (
        F.relu(0.7 - shift - logits[truth.bool()]).mean()
        + F.relu(logits[~truth.bool()] + 0.3 - shift).mean()
    )
    return focal + 0.5 * separation + 1e-4 * sum(w.square().sum() for w in model.parameters())


def train(data, cfg, seed):
    model = build(cfg)
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    best = (-1.0, -math.inf)
    history = []
    for epoch in range(cfg["epochs"]):
        model.train()
        opt.zero_grad()
        z, _, _ = model.encode(data["x"], data["support"])
        loss = objective(model, model.decode(z, *data["train"]), target(data["train"]), epoch)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        model.eval()
        with torch.no_grad():
            z, _, _ = model.encode(data["x"], data["support"])
            pred = model.decode(z, *data["val"])
            val = target(data["val"])
            key = (
                float(roc_auc_score(val, pred)),
                -F.binary_cross_entropy_with_logits(pred, val).item(),
            )
            if key > best:
                best = key
                state = {"epoch": epoch + 1, "weights": copy.deepcopy(model.state_dict())}
            history.append(dict(epoch=epoch + 1, loss=loss.item(), val_auc=key[0], val_bce=-key[1]))
    return state, history


def support_pairs(g):
    return sorted({tuple(sorted(e)) for e in g.T.tolist()})


def mask_edges(edges, remove):
    kept = [pair for pair in edges if pair not in remove]
    idx = torch.tensor(kept, dtype=torch.long).reshape(-1, 2).T
    return torch.cat((idx, idx.flip(0)), 1)


@torch.no_grad()
def evaluate(data, state, cfg, seed):
    model = build(cfg)
    model.load_state_dict(state["weights"])
    model.eval()
    # Keep original adjacency order. Tied scores must not change simply
    # because a control rebuilt the same graph in a different order.
    edges = [tuple(e) for e in data["support"].T.tolist() if e[0] < e[1]]
    queries = torch.cat(data["test"], 1).T.tolist()
    test_nodes = set(v for p in queries for v in p)
    y = target(data["test"]).numpy()
    z, attention, selected = model.encode(data["x"], data["support"], explain=True)
    raw = model.decode(z, *data["test"]).numpy()
    base = float(roc_auc_score(y, raw))
    metrics = dict(roc_auc=base, ap=float(average_precision_score(y, raw)))
    adj = [set() for _ in data["nodes"]]
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    cn = [adj[u] & adj[v] for u, v in queries]
    for name, values in {
        "common_neighbors": [len(a) for a in cn],
        "adamic_adar": [sum(1 / math.log(len(adj[w])) for w in sorted(a)) for a in cn],
        "degree_product": [len(adj[u]) * len(adj[v]) for u, v in queries],
    }.items():
        metrics[name + "_auc"] = float(roc_auc_score(y, values))
    importance = {}
    for node in sorted(test_nodes):
        for neighbor, score in zip(selected.get(node, []), attention[node]):
            edge = tuple(sorted((node, neighbor)))
            importance[edge] = max(importance.get(edge, 0.0), float(score))
    candidates = sorted(e for e in edges if set(e) & test_nodes)
    if not candidates:
        raise ValueError("No test endpoint has an incident support edge")
    budget = min(len(importance), len(edges) - 1, max(1, round(len(candidates) * cfg["budget"])))
    if budget < 1:
        raise ValueError("No selected edges available for a controlled comparison")
    top = sorted(importance, key=lambda e: (-importance[e], e))[:budget]

    def perturb(chosen):
        g = mask_edges(edges, set(chosen))
        z, _, _ = model.encode(data["x"], g)
        pred = model.decode(z, *data["test"]).numpy()
        return dict(
            auc_drop=base - float(roc_auc_score(y, pred)),
            absolute_change=float(np.mean(np.abs(pred - raw))),
        )

    ref = perturb(top)
    rng = random.Random(seed + 11)
    controls = [perturb(rng.sample(candidates, budget)) for _ in range(cfg["trials"])]
    for key in ref:
        metrics["top_" + key] = ref[key]
        metrics["random_" + key] = float(np.mean([m[key] for m in controls]))
    return dict(
        metrics=metrics,
        removed=budget,
        controls=controls,
        selected_epoch=state["epoch"],
        counts={k: data[k][0].size(1) for k in ("train", "val", "test")},
        support_size=len(edges),
        nodes=len(adj),
        test_pairs=queries,
        base_scores=raw.tolist(),
        removed_pairs=top,
    )

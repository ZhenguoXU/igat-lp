import random

import torch

from igat_lp import paper


def test_held_out_pairs_and_training_negatives_are_disjoint():
    d = paper.prepare(None, paper.DEFAULTS, 42)

    def pairs(t):
        return {tuple(sorted(x)) for x in t.T.tolist()}

    seen = pairs(d["graph"])
    assert seen == pairs(d["train"])
    for group in (d["val"], d["test"]):
        for tensor in group:
            assert not pairs(tensor) & seen
            seen.update(pairs(tensor))
    assert seen == d["excluded"]
    assert not set(paper.negatives(d["n"], seen, 10, random.Random(3))) & seen


def test_batched_attention_matches_reference_and_reweights():
    torch.manual_seed(137)
    m, _ = paper.networks(paper.DEFAULTS)
    m.eval()
    d = paper.prepare(None, paper.DEFAULTS, 43)
    layer = m.gat_layer2
    x = torch.randn(d["n"], paper.DEFAULTS["width"])
    ref, _, _ = layer(x, d["graph"], temperature=0.3)
    z, neighbors, alpha = paper.attend(layer, x, d["neighbors"], 0.3)
    torch.testing.assert_close(z, ref, atol=2e-6, rtol=1e-5)
    eligible = (alpha > 0).sum(1) >= 2
    mask = torch.full((len(x),), -1)
    mask[eligible] = (
        neighbors[eligible].gather(1, alpha[eligible].argmax(1, keepdim=True)).flatten()
    )
    _, _, after = paper.attend(layer, x, d["neighbors"], 0.3, mask)
    assert eligible.any() and not after[neighbors == mask[:, None]].any()
    torch.testing.assert_close(after[eligible].sum(1), torch.ones(int(eligible.sum())))
    torch.testing.assert_close(after[~eligible], alpha[~eligible])

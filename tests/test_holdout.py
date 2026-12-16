from igat_lp.study import DEFAULTS, evaluate, mask_edges, prepare, support_pairs, train


def test_train_validation_test_and_reverse_edges_are_disjoint():
    d = prepare(None, DEFAULTS, 3)
    groups = [set(support_pairs(d["support"]))]
    for key in ("train", "val", "test"):
        groups.extend(set(support_pairs(g)) for g in d[key])
    assert len(set.union(*groups)) == sum(map(len, groups))
    edges = support_pairs(d["support"])
    assert support_pairs(mask_edges(edges, {edges[0]})) == edges[1:]


def test_same_budget_for_the_whole_test_set():
    c = dict(DEFAULTS, epochs=1, trials=2)
    d = prepare(None, c, 3)
    weights, _ = train(d, c, 3)
    report = evaluate(d, weights, c, 3)
    assert len(report["controls"]) == 2
    assert len(report["base_scores"]) == 2 * d["test"][0].size(1)
    assert len(set(report["removed_pairs"])) == report["removed"] > 0


def test_no_op_deletion_preserves_exact_message_order():
    d = prepare(None, DEFAULTS, 19)
    edges = [tuple(e) for e in d["support"].T.tolist() if e[0] < e[1]]
    assert mask_edges(edges, set()).equal(d["support"])

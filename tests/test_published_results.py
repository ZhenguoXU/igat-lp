import json
import statistics
from pathlib import Path

import pytest

from igat_lp.revision import planetoid_order


def reference():
    data = json.loads(
        (Path(__file__).resolve().parents[1] / "benchmarks/paper.json").read_text(encoding="utf8")
    )
    assert [r["seed"] for r in data["runs"]] == data["config"]["seeds"]
    for key, row in data["summary"].items():
        values = [r["metrics"][key] for r in data["runs"]]
        assert row["mean"] == pytest.approx(statistics.mean(values))
        assert row["sd"] == pytest.approx(statistics.pstdev(values))
    return data


def test_planetoid_uses_column_major_order_before_the_permutation():
    assert planetoid_order([(1, 2), (0, 2), (0, 1)]) == [
        (1, 0),
        (2, 0),
        (0, 1),
        (2, 1),
        (0, 2),
        (1, 2),
    ]


def test_published_interventions():
    ref = reference()
    for r, check in zip(ref["runs"], ref["checks"], strict=True):
        m = r["metrics"]
        assert check["training_edges"] + check["validation_edges"] + check["test_edges"] == 5278
        assert check["eligible"] <= check["endpoints"]
        assert len(check["controls"]) == ref["config"]["trials"]
        assert m["other_auc_drop"] == pytest.approx(
            statistics.mean(t["auc_drop"] for t in check["controls"])
        )
        assert m["paired_drop_gap"] == pytest.approx(m["top_auc_drop"] - m["other_auc_drop"])

"""Checks for scripts/qualitative.py on fake data. Run: ``uv run pytest``."""

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import qualitative as q


def test_ranks():
    assert q.ranks([0.1, 0.9, 0.5]) == [3, 1, 2]


def test_cases_for():
    got = {"cosine": False, "cross_encoder": True, "gnn_k0": True, "gnn": False, "hybrid": False}
    assert q.cases_for(got, "none linked") == ["ce_beats_cosine", "edges_hurt", "hybrid_drops_ce"]
    assert q.cases_for(got, "all linked") == ["ce_beats_cosine", "linked_gnn_misses", "hybrid_drops_ce"]
    assert q.cases_for({m: False for m in q.METHODS}, "none linked") == ["all_miss"]


def row(qid, hops, gold_idx, n=10, words=3):
    ps = [{"doc_id": f"{qid}_{j}", "title": f"T{j}", "text": " ".join(["w"] * words), "is_supporting": j in gold_idx}
          for j in range(n)]
    return {"question_id": qid, "question": "who is it", "answer": "x", "hops": hops, "question_type": f"{hops}hop",
            "passages": ps, "gold_support_ids": [f"{qid}_{j}" for j in gold_idx]}


def test_find_candidates_sorts_by_hops_then_length():
    dev = [row("a", 2, [0, 1]), row("b", 3, [0, 1, 2]), row("c", 2, [0, 1], words=1)]
    good = [[1.0, 0.9, 0.8] + [0.0] * 7 for _ in dev]   # gold first: all_gold@5 = 1
    bad = [[-1.0] * 3 + [0.0] * 7 for _ in dev]          # gold ranked 8-10: all_gold@5 = 0
    scores = {"cosine": bad, "cross_encoder": good, "gnn_k0": bad, "gnn": bad, "hybrid": good}
    torch.manual_seed(0)
    vecs = {d["question_id"]: torch.randn(10, 8) for d in dev}
    found = q.find_candidates(dev, vecs.__getitem__, scores, neighbors=2)
    order = [d["question_id"] for d in found["ce_beats_cosine"]]
    assert order[0] == "b"                      # 3 hops first
    assert order[1:] == ["c", "a"]              # then shorter
    assert found["hybrid_drops_ce"] == [] and found["all_miss"] == []
    b = found["ce_beats_cosine"][0]
    assert [g["ranks"]["cross_encoder"] for g in b["gold"]] == [1, 2, 3]
    md = q.to_markdown(found, "fake")
    assert "## ce_beats_cosine" in md and "_No questions in this case._" in md

"""Checks for the loaders' normalization (no downloads). Run: ``uv run pytest``."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pytest
from datasets import Dataset, DatasetDict

from gnn_rerank import data


def wiki_example(**extra):
    return {
        "id": "x1", "question": "q", "answer": "a",
        "context": {"title": ["A", "B", "C"], "sentences": [[" a1", " a2"], ["b1"], ["c1"]]},
        "supporting_facts": {"title": ["A", "C"], "sent_id": [0, 0]},
        **extra,
    }


def test_wiki_style_metadata():
    r = data._normalize_wiki_style(wiki_example(type="bridge"), "hotpotqa")
    assert r["question_type"] == "bridge" and r["hops"] == 2
    assert r["gold_support_ids"] == ["x1_0", "x1_2"] and r["passages"][0]["text"] == "a1 a2"
    assert data._normalize_wiki_style(wiki_example(), "2wiki")["question_type"] == "unknown"


def test_musique_hops():
    ex = {"id": "3hop1__123_456_789", "question": "q", "answer": "a", "answer_aliases": [],
          "paragraphs": [{"title": "T", "paragraph_text": "p", "is_supporting": True}] * 3}
    r = data._normalize_musique(ex)
    assert r["hops"] == 3 and r["question_type"] == "3hop"
    assert data._musique_hops({"id": "weird", "question_decomposition": [1, 2, 3, 4]}) == 4


def split_rows(dataset, golds):
    """One question per entry of ``golds``; each entry lists that question's gold passage texts."""
    rows = []
    for i, texts in enumerate(golds):
        passages = [data._passage(f"q{i}", j, "T", text, True) for j, text in enumerate(texts)]
        passages.append(data._passage(f"q{i}", len(texts), "T", f"distractor {i}", False))
        rows.append(data._row(f"q{i}", "q", "a", [], passages, dataset))
    return DatasetDict({"train": Dataset.from_list(rows), "dev": Dataset.from_list(rows[:2])})


def test_gold_groups_follow_chains():
    ds = split_rows("musique", [["x", "a"], ["x", "y"], ["y", "b"], ["c", "d"]])["train"]
    groups = data.gold_groups(ds)
    assert groups[0] == groups[1] == groups[2] != groups[3]  # q0 and q2 are linked only through q1


def test_grouped_split_shares_no_gold_passages():
    pairs = [[f"shared {i // 2}", f"own {i}"] for i in range(40)]  # questions 2k and 2k+1 share a gold passage
    ds = split_rows("musique", pairs)
    out = data.split_train_val(ds)  # musique is in GROUPED_VAL
    assert len(out["val"]) == 4 and len(out["train"]) == 36
    assert data.gold_overlap(out["train"], out["val"]) == 0.0
    assert sorted(out["val"]["question_id"]) == sorted(data.split_train_val(ds)["val"]["question_id"])  # deterministic
    assert data.gold_overlap(out["train"], data.split_train_val(ds, grouped=False, seed=1)["val"]) > 0  # the old split leaks


def test_other_datasets_keep_the_random_split():
    out = data.split_train_val(split_rows("hotpotqa", [[f"shared {i // 2}", f"own {i}"] for i in range(40)]))
    assert len(out["val"]) == 4 and len(out["train"]) == 36


def test_grouped_split_needs_a_small_enough_group():
    with pytest.raises(ValueError, match="no group"):
        data.split_train_val(split_rows("musique", [["x", f"own {i}"] for i in range(10)]))  # one group of 10

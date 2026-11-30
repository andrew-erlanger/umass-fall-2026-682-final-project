"""C1: find dev questions that make good qualitative examples.

    uv run python scripts/qualitative.py runs/musique-full-v2

Reads a finished ``run_full.py`` folder (dev data, dev embeddings, dev scores),
sorts dev questions into the cases below, and writes the most readable
candidates of each case to ``results/qualitative_candidates.md`` for a person
to pick from. Nothing is plotted; ``analysis/results_analysis.ipynb`` already
draws example graphs.

Cases (a method "gets" a question when all_gold@5 is 1):

    ce_beats_cosine    cross-encoder gets it, cosine does not
    linked_gnn_misses  gold passages all linked in the graph, cross-encoder gets it, GNN does not
    edges_help         GNN gets it, the no-edge GNN and cosine do not
    edges_hurt         no-edge GNN gets it, GNN does not, no gold-to-gold edge
    hybrid_drops_ce    cross-encoder gets it, the hybrid does not (the known leak)
    all_miss           no method gets it

Within a case, questions with more hops come first, then shorter ones (question
plus gold passages), since those read best on a poster.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # for connectivity.gold_links

METHODS = ("cosine", "cross_encoder", "gnn_k0", "gnn", "hybrid")
CASES = {
    "ce_beats_cosine": "Cross-encoder gets all gold into the top 5, cosine does not",
    "linked_gnn_misses": "Gold passages all linked in the graph, cross-encoder gets them, GNN does not",
    "edges_help": "GNN gets all gold into the top 5, the no-edge GNN and cosine do not",
    "edges_hurt": "No-edge GNN gets all gold, GNN does not, and no gold-to-gold edge",
    "hybrid_drops_ce": "Cross-encoder gets all gold, the hybrid does not (known in-sample leak)",
    "all_miss": "No method gets all gold into the top 5",
}


def ranks(scores) -> list[int]:
    """1-based rank of each passage under ``scores`` (best = 1), ties by position."""
    from gnn_rerank import eval as ev

    out = [0] * len(scores)
    for r, j in enumerate(ev.ranking(scores), 1):
        out[j] = r
    return out


def cases_for(got: dict[str, bool], group: str) -> list[str]:
    """Which cases a question belongs to, given which methods got it and its link group."""
    c = []
    if got["cross_encoder"] and not got["cosine"]:
        c.append("ce_beats_cosine")
    if group == "all linked" and got["cross_encoder"] and not got["gnn"]:
        c.append("linked_gnn_misses")
    if got["gnn"] and not got["gnn_k0"] and not got["cosine"]:
        c.append("edges_help")
    if group == "none linked" and got["gnn_k0"] and not got["gnn"]:
        c.append("edges_hurt")
    if got["cross_encoder"] and not got["hybrid"]:
        c.append("hybrid_drops_ce")
    if not any(got.values()):
        c.append("all_miss")
    return c


def find_candidates(dev, passage_embeddings, scores: dict[str, list], neighbors: int, per_case: int = 5) -> dict[str, list[dict]]:
    """``{case: [candidate, ...]}``, best first. ``passage_embeddings(question_id)``
    returns that question's passage vectors; ``scores[method][i]`` aligns with ``dev[i]``."""
    from connectivity import gold_links

    from gnn_rerank import eval as ev

    found: dict[str, list[dict]] = {c: [] for c in CASES}
    for i, row in enumerate(dev):
        gold_ids = set(row["gold_support_ids"])
        gold = [p["doc_id"] in gold_ids for p in row["passages"]]
        got = {m: ev.question_metrics(row, scores[m][i])["all_gold@5"] == 1.0 for m in METHODS}
        group, kinds = gold_links(passage_embeddings(row["question_id"]), gold, neighbors)
        matched = cases_for(got, group)
        if not matched:
            continue
        rk = {m: ranks(scores[m][i]) for m in METHODS}
        words = len(row["question"].split()) + sum(len(p["text"].split()) for p, g in zip(row["passages"], gold) if g)
        cand = {
            "index": i,
            "question_id": row["question_id"],
            "question": row["question"],
            "answer": row["answer"],
            "hops": row["hops"],
            "question_type": row["question_type"],
            "group": group,
            "gold_gold_edges": kinds["gold-gold"],
            "words": words,
            "got": got,
            "gold": [
                {"title": p["title"], "text": p["text"], "ranks": {m: rk[m][j] for m in METHODS}}
                for j, (p, g) in enumerate(zip(row["passages"], gold)) if g
            ],
        }
        for c in matched:
            found[c].append(cand)
    for c in found:
        found[c].sort(key=lambda d: (-d["hops"], d["words"]))
        found[c] = found[c][:per_case]
    return found


def to_markdown(found: dict[str, list[dict]], dataset: str) -> str:
    lines = [f"# Qualitative candidates: {dataset} dev", "",
             "Ranks are 1 = best. A method gets a question when every gold passage is in its top 5.", ""]
    for case, items in found.items():
        lines += [f"## {case}", "", CASES[case], ""]
        if not items:
            lines += ["_No questions in this case._", ""]
            continue
        for d in items:
            lines += [
                f"### {d['question_id']} ({d['hops']} hops, {d['question_type']}, gold {d['group']})",
                "",
                f"**Q:** {d['question']}  ",
                f"**A:** {d['answer']}",
                "",
                "| Gold passage | " + " | ".join(METHODS) + " |",
                "|---|" + "---|" * len(METHODS),
            ]
            for g in d["gold"]:
                lines.append(f"| {g['title']} | " + " | ".join(str(g["ranks"][m]) for m in METHODS) + " |")
            lines.append("")
            for g in d["gold"]:
                lines.append(f"- **{g['title']}:** {g['text']}")
            lines.append("")
    return "\n".join(lines)


def main() -> None:
    from datasets import load_from_disk

    from gnn_rerank import eval as ev
    from gnn_rerank import graph

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="a finished run_full.py folder")
    ap.add_argument("--per-case", type=int, default=5)
    args = ap.parse_args()
    run = json.loads((args.run / "run.json").read_text())
    dev = load_from_disk(str(args.run / "prepared" / run["dataset"] / "data"))["dev"]
    emb = graph.cached_embeddings(dev, args.run / "embeddings" / "dev.pt", device="cpu")
    scores = {m: ev.aligned(dev, ev.load_scores(args.run / "results" / f"{m}_dev.jsonl")) for m in METHODS}

    found = find_candidates(dev, lambda qid: emb.get(qid)[1], scores, run["neighbors"], args.per_case)
    out = args.run / "results"
    (out / "qualitative_candidates.md").write_text(to_markdown(found, run["dataset"]))
    (out / "qualitative_candidates.json").write_text(json.dumps(found, indent=1))
    for case, items in found.items():
        print(f"{case:18s} {len(items)} candidates" + (f", first: {items[0]['question_id']}" if items else ""))
    print(f"wrote {out / 'qualitative_candidates.md'}")


if __name__ == "__main__":
    main()

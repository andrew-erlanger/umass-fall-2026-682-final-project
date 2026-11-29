"""RQ2: does a reranker do better when the gold passages are linked in the passage graph?

    uv run python scripts/connectivity.py runs/musique-full-v2

Reads a finished ``run_full.py`` folder (dev data, dev embeddings, dev scores),
rebuilds each question's kNN graph and sorts questions by how their gold
passages sit in it:

    all linked    the gold passages form one connected piece using gold-to-gold edges only
    some linked   at least one gold-to-gold edge, but not one piece
    none linked   no gold-to-gold edge

Prints all_gold@5 per group and reranker, and writes ``results/connectivity.md``.
Labels are used only to group questions here, never to build the graph.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from datasets import load_from_disk

from gnn_rerank import eval as ev
from gnn_rerank import graph

GROUPS = ("all linked", "some linked", "none linked")
METHODS = ("cosine", "cross_encoder", "gnn_k0", "gnn", "hybrid")


def gold_links(passages, gold: list[bool], neighbors: int) -> tuple[str, Counter]:
    """The question's group, and its undirected edges counted by what they join."""
    edges = {(min(a, b), max(a, b)) for a, b in graph.knn_edges(passages, neighbors).t().tolist()}
    kinds = Counter("gold-gold" if gold[a] and gold[b] else "gold-distractor" if gold[a] or gold[b] else "distractor-distractor" for a, b in edges)
    linked = defaultdict(set)
    for a, b in edges:
        if gold[a] and gold[b]:
            linked[a].add(b)
            linked[b].add(a)
    nodes = [i for i, g in enumerate(gold) if g]
    seen, stack = {nodes[0]}, [nodes[0]]
    while stack:
        for b in linked[stack.pop()] - seen:
            seen.add(b)
            stack.append(b)
    group = "all linked" if len(seen) == len(nodes) else "some linked" if kinds["gold-gold"] else "none linked"
    return group, kinds


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="a finished run_full.py folder")
    ap.add_argument("--metric", default="all_gold@5")
    args = ap.parse_args()
    run = json.loads((args.run / "run.json").read_text())
    dev = load_from_disk(str(args.run / "prepared" / run["dataset"] / "data"))["dev"]
    emb = graph.cached_embeddings(dev, args.run / "embeddings" / "dev.pt", device="cpu")
    scores = {m: ev.aligned(dev, ev.load_scores(args.run / "results" / f"{m}_dev.jsonl")) for m in METHODS}

    hits: dict[tuple[str, str], dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    kinds: Counter = Counter()
    for i, row in enumerate(dev):
        gold_ids = set(row["gold_support_ids"])
        group, k = gold_links(emb.get(row["question_id"])[1], [p["doc_id"] in gold_ids for p in row["passages"]], run["neighbors"])
        kinds += k
        for m in METHODS:
            value = ev.question_metrics(row, scores[m][i])[args.metric]
            hits[("all", group)][m].append(value)
            hits[(f"{row['hops']} hops", group)][m].append(value)

    total = sum(kinds.values())
    lines = [
        f"{run['dataset']} dev, {len(dev)} questions, kNN graph with k={run['neighbors']}, {args.metric}.",
        "",
        "Edges: " + ", ".join(f"{kinds[k] / total:.1%} {k}" for k in ("gold-gold", "gold-distractor", "distractor-distractor")) + ".",
        "",
        "| Questions | Gold passages | n | " + " | ".join(METHODS) + " |",
        "|---|---|---|" + "---|" * len(METHODS),
    ]
    for scope in ["all"] + sorted({s for s, _ in hits} - {"all"}):
        for group in GROUPS:
            cell = hits.get((scope, group))
            if cell:
                n = len(cell[METHODS[0]])
                lines.append(f"| {scope} | {group} | {n} | " + " | ".join(f"{sum(cell[m]) / n:.1%}" for m in METHODS) + " |")
    text = "\n".join(lines) + "\n"
    (args.run / "results" / "connectivity.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

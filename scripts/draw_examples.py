"""C1: draw qualitative examples as passage graphs, one panel per question.

    uv run python scripts/draw_examples.py runs/musique-full-v2 \
        4hop1__473563_309800_355213_203322 4hop1__777217_32392_823060_610794 \
        --out analysis/figures/06_qualitative_examples.png

Each panel is one question's kNN passage graph (the same graph the GNN sees):
gold passages are red and lettered, with their rank under each method in a table
below the graph; distractors are grey. Thick red edges join two gold passages. Pick question ids with
``scripts/qualitative.py``. Gold labels are used only for colouring.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

GOLD, DISTRACTOR = "#8b1a1a", "#c9ccd1"
SHOW = {"cosine": "Cos", "cross_encoder": "CE", "gnn_k0": "GNN-0", "gnn": "GNN"}


STATES = {", North Carolina": ", NC", ", South Carolina": ", SC", ", California": ", CA"}


def short_title(title: str, width: int = 30) -> str:
    """Passage title for a table cell: drop "(film)"-style notes, abbreviate a few states."""
    import re

    title = re.sub(r"\s*\([^)]*\)", "", title)
    for long, short in STATES.items():
        title = title.replace(long, short)
    return textwrap.shorten(title, width, placeholder="…")


def ranks(scores) -> list[int]:
    from gnn_rerank import eval as ev

    out = [0] * len(scores)
    for r, j in enumerate(ev.ranking(scores), 1):
        out[j] = r
    return out


def draw_question(ax, row, passages, scores: dict[str, list[float]], neighbors: int, title: str = "", fs: float = 1.0, compact: bool = False) -> None:
    """Draw one question's passage graph on ``ax``."""
    import networkx as nx

    from gnn_rerank import graph

    gold_ids = set(row["gold_support_ids"])
    gold = [p["doc_id"] in gold_ids for p in row["passages"]]
    edges = {(min(a, b), max(a, b)) for a, b in graph.knn_edges(passages, neighbors).t().tolist()}
    rk = {m: ranks(s) for m, s in scores.items()}

    G = nx.Graph()
    G.add_nodes_from(range(len(gold)))
    G.add_edges_from(edges)
    pos = nx.spring_layout(G, seed=7, k=1.1, iterations=200)

    for kind, color, width, alpha in [("dd", "#d6d8dc", 0.8, 0.8), ("gd", "#9aa0a8", 1.0, 0.9), ("gg", GOLD, 3.2, 1.0)]:
        sel = [(a, b) for a, b in edges if {"dd": not gold[a] and not gold[b],
                                              "gd": gold[a] != gold[b],
                                              "gg": gold[a] and gold[b]}[kind]]
        nx.draw_networkx_edges(G, pos, edgelist=sel, ax=ax, edge_color=color, width=width, alpha=alpha)
    dist = [j for j, g in enumerate(gold) if not g]
    gnodes = [j for j, g in enumerate(gold) if g]
    nx.draw_networkx_nodes(G, pos, nodelist=dist, ax=ax, node_color=DISTRACTOR, node_size=140 * fs, edgecolors="#8a8f96", linewidths=0.6)
    nx.draw_networkx_nodes(G, pos, nodelist=gnodes, ax=ax, node_color=GOLD, node_size=480 * fs, edgecolors="white", linewidths=1.5)

    # Letter each gold node (A, B, ...) and list its ranks in a table under the graph,
    # so labels never overlap when gold passages sit close together.
    letters = {j: chr(ord("A") + k) for k, j in enumerate(sorted(gnodes, key=lambda j: rk["cross_encoder"][j]))}
    nx.draw_networkx_labels(G, pos, labels=letters, ax=ax, font_size=10 * fs, font_color="white", font_weight="bold")
    methods = [m for m in SHOW if m in rk]
    order = sorted(gnodes, key=lambda j: letters[j])
    if compact:  # letters and ranks only; passage names go in the caption
        cols = ["Gold"] + [SHOW[m] for m in methods]
        cells = [[letters[j]] + [str(rk[m][j]) for m in methods] for j in order]
        widths = [0.16] + [0.21] * len(methods)
    else:
        cols = ["", "Gold passage"] + [SHOW[m] for m in methods]
        cells = [[letters[j], short_title(row["passages"][j]["title"])] + [str(rk[m][j]) for m in methods] for j in order]
        widths = [0.06, 0.50] + [0.11] * len(methods)
    table = ax.table(cellText=cells, colLabels=cols, loc="bottom", cellLoc="center", colWidths=widths)
    table.auto_set_font_size(False)
    table.set_fontsize(9 * fs)
    table.scale(1, 1.35 * fs)
    for (r, c), cell in table.get_celld().items():
        cell.set_edgecolor("#d0d3d8")
        if r == 0:
            cell.set_text_props(weight="bold")
            cell.set_facecolor("#f3f4f6")
        elif c == 0:
            cell.set_facecolor(GOLD)
            cell.set_text_props(color="white", weight="bold")
        elif c == 1 and not compact:
            cell.set_text_props(ha="left")
        elif int(cell.get_text().get_text()) > 5:  # outside the top 5: this method misses it
            cell.set_text_props(color=GOLD, weight="bold")

    q = "\n".join(textwrap.wrap(row["question"], int(62 / fs)))
    head = f"$\\bf{{{title.replace(' ', '~')}}}$" if title else ""  # bold panel title
    if compact:
        ax.set_title(head, fontsize=11 * fs, loc="center")
    else:
        ax.set_title(f"{head}\nQ: {q}\nA: {row['answer']}", fontsize=10 * fs, loc="left")
    ax.margins(0.18)
    ax.axis("off")


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from datasets import load_from_disk

    from gnn_rerank import eval as ev
    from gnn_rerank import graph

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run", type=Path, help="a finished run_full.py folder")
    ap.add_argument("question_ids", nargs="+")
    ap.add_argument("--titles", nargs="*", default=None, help="one panel title per question")
    ap.add_argument("--out", type=Path, default=Path("analysis/figures/06_qualitative_examples.png"))
    ap.add_argument("--poster", action="store_true", help="larger text, sized for a poster panel")
    ap.add_argument("--compact", action="store_true", help="graphs and rank tables only, for a small poster box")
    args = ap.parse_args()

    run = json.loads((args.run / "run.json").read_text())
    dev = load_from_disk(str(args.run / "prepared" / run["dataset"] / "data"))["dev"]
    emb = graph.cached_embeddings(dev, args.run / "embeddings" / "dev.pt", device="cpu")
    index = {qid: i for i, qid in enumerate(dev["question_id"])}
    missing = [q for q in args.question_ids if q not in index]
    if missing:
        raise SystemExit(f"not in {run['dataset']} dev: {missing}")
    # aligned() also checks each question's passage order matches the scores
    scores = {m: ev.aligned(dev, ev.load_scores(args.run / "results" / f"{m}_dev.jsonl")) for m in SHOW}

    n = len(args.question_ids)
    if args.compact:
        fs, size = 1.5, (4.6 * n, 6.4)
    else:
        fs, size = (1.45 if args.poster else 1.0), ((6.0 if args.poster else 7.2) * n, 8.6)
    fig, axes = plt.subplots(1, n, figsize=size, squeeze=False)
    titles = args.titles or [""] * n
    for ax, qid, title in zip(axes[0], args.question_ids, titles):
        row = dev[index[qid]]
        draw_question(ax, row, emb.get(qid)[1], {m: scores[m][index[qid]] for m in SHOW}, run["neighbors"], title, fs, args.compact)

    legend = [
        Line2D([], [], marker="o", ls="", ms=11, mfc=GOLD, mec="white", label="Gold (supporting) passage"),
        Line2D([], [], marker="o", ls="", ms=7, mfc=DISTRACTOR, mec="#8a8f96", label="Distractor passage"),
        Line2D([], [], color=GOLD, lw=3, label="Gold–gold edge"),
        Line2D([], [], color="#9aa0a8", lw=1, label="Other kNN edge"),
    ]
    if args.compact:
        legend = legend[:3]
        legend[0].set_label("Gold passage")
        legend[1].set_label("Distractor")
    fig.legend(handles=legend, loc="lower center", ncol=len(legend), frameon=False, fontsize=9.5 * fs)
    if not (args.poster or args.compact):  # on the poster this goes in the figure caption instead
        fig.text(0.5, 0.045, f"Table: each gold passage's rank (1 = best) under each reranker; GNN-0 = GNN with no edges. kNN graph, k={run['neighbors']}.",
                 ha="center", fontsize=9 * fs, color="#555")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.subplots_adjust(bottom=0.36 if args.compact else 0.30, top=0.93 if args.compact else None, wspace=0.12)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()

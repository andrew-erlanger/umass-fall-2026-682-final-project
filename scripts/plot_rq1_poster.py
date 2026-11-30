"""Poster Fig. 5 (RQ1): all_gold@5 for the main rerankers on all three datasets.

    uv run python scripts/plot_rq1_poster.py --out analysis/figures/fig5_rq1_poster.png

Reads the "Dev, all questions" table from docs/results/{hotpotqa,2wiki,musique}.md,
the committed full-run results, so the figure always matches the docs. One panel,
one metric, poster colours, and the same method names as Fig. 8.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATASETS = {"HotpotQA": "hotpotqa", "2Wiki": "2wiki", "MuSiQue": "musique"}
# row label in the docs -> label on the poster (same names as Fig. 8)
METHODS = {
    "Cosine (BGE-base)": "Cosine",
    "Cross-encoder, fine-tuned": "CE",
    "GNN, no edges": "GNN-0",
    "GNN": "GNN",
    "Hybrid": "Hybrid*",
}
COLORS = {"HotpotQA": "#1f2d3d", "2Wiki": "#6b8cae", "MuSiQue": "#d4a24c"}  # navy, steel, gold: no red


def dev_table(path: Path, metric: str) -> dict[str, float]:
    """``{row label: value in %}`` for ``metric`` from the doc's "Dev, all questions" table."""
    text = path.read_text()
    section = text.split("## Dev, all questions", 1)[1].split("\n## ", 1)[0]
    rows = [line for line in section.splitlines() if line.startswith("|")]
    header = [c.strip() for c in rows[0].strip("|").split("|")]
    col = header.index(metric)
    out = {}
    for line in rows[2:]:  # skip header and |---| line
        cells = [c.strip() for c in line.strip("|").split("|")]
        name = re.sub(r"\*\*", "", cells[0])
        out[name] = float(cells[col].rstrip("%"))
    return out


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--metric", default="all_gold@5")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis" / "figures" / "fig5_rq1_poster.png")
    args = ap.parse_args()

    values = {ds: dev_table(ROOT / "docs" / "results" / f"{f}.md", args.metric) for ds, f in DATASETS.items()}
    for ds, table in values.items():
        missing = [m for m in METHODS if m not in table]
        if missing:
            raise SystemExit(f"{ds}: rows not found in its results doc: {missing}")

    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(METHODS))
    w = 0.27
    for k, ds in enumerate(DATASETS):
        vals = [values[ds][m] for m in METHODS]
        bars = ax.bar(x + (k - 1) * w, vals, w * 0.92, color=COLORS[ds], label=ds)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.2, f"{v:.1f}", ha="center", va="bottom", fontsize=11.5)

    ax.set_xticks(x, list(METHODS.values()), fontsize=16, fontweight="bold")
    ax.set_ylabel(f"{args.metric} on dev (%)", fontsize=15)
    ax.set_ylim(0, 108)
    ax.tick_params(axis="y", labelsize=13)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color="#e3e6ea", lw=0.8)
    ax.set_axisbelow(True)
    ax.legend(fontsize=14, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.1))
    fig.text(0.99, 0.01, "*in-sample CE training leak", ha="right", fontsize=12, color="#555", style="italic")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=250)
    print(f"wrote {args.out}")
    for ds in DATASETS:
        print(ds, {METHODS[m]: values[ds][m] for m in METHODS})


if __name__ == "__main__":
    main()

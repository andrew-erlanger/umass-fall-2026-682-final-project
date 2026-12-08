"""Side experiments for ideas.md: skip connection, edge weights, cosines-only GNN.

Not part of the project's results. Reads a finished MuSiQue run folder (never
writes to it) and puts everything under ideas-runs/ in this worktree.

    uv run python experiments/ladder.py prepare            # once: cache tensors
    uv run python experiments/ladder.py run gnn --seed 682 # one model
    uv run python experiments/ladder.py all --jobs 4       # every config x seed not yet done
    uv run python experiments/ladder.py summary            # tables from finished runs

Training recipe is the project's (train_gnn.py): AdamW 1e-3, weight decay 1e-4,
32 questions a batch, 30 epochs, per-passage binary cross-entropy, gradient
clip 1.0, keep the epoch with the best validation all_gold@5 (ties: recall@5).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "runs" / "ladder-musique-v0"
SOURCE = HERE.parent / "runs" / "musique-full-v2"
SEEDS = (682, 683, 684)
GROUPS = ("all linked", "some linked", "none linked")

# feat: raw = 768 passage numbers + question cosine (today's model)
#       cos = question cosine only;  cos4 = cosine plus three within-question versions of it
# k: neighbours per passage.  ew: passage-to-passage cosine on each edge.
# ce: cross-encoder score as one more node input (the hybrid).
# skip: score = a * own + b + g * network, own = question cosine ("cos") or cross-encoder score ("ce").
CONFIGS = {
    "gnn": dict(feat="raw", k=3),
    "gnn_k0": dict(feat="raw", k=0),
    "gnn+ew": dict(feat="raw", k=3, ew=True),
    "gnn+skip": dict(feat="raw", k=3, skip="cos"),
    "gnn+skip+ew": dict(feat="raw", k=3, skip="cos", ew=True),
    "geo_plain": dict(feat="cos", k=3),
    "geo_k0": dict(feat="cos", k=0),
    "geo": dict(feat="cos", k=3, ew=True),
    "geo4": dict(feat="cos4", k=3, ew=True),
    "geo+skip": dict(feat="cos", k=3, ew=True, skip="cos"),
    "geo4+skip": dict(feat="cos4", k=3, ew=True, skip="cos"),
    "hybrid": dict(feat="raw", k=3, ce=True),
    "hybrid+skip": dict(feat="raw", k=3, ce=True, skip="ce"),
    "geo4-hybrid+skip": dict(feat="cos4", k=3, ew=True, ce=True, skip="ce"),
}


# ---------------------------------------------------------------- data

def knn_edges(p: torch.Tensor, k: int) -> torch.Tensor:
    """Same rule as gnn_rerank.graph.knn_edges: top-k by cosine, both directions, no duplicates."""
    n = p.shape[0]
    k = min(k, max(0, n - 1))
    if k == 0:
        return torch.empty((2, 0), dtype=torch.long)
    sim = p @ p.T
    sim.fill_diagonal_(-torch.inf)
    nearest = sim.argsort(dim=1, descending=True, stable=True)[:, :k]
    edges = torch.stack([torch.arange(n).repeat_interleave(k), nearest.flatten()])
    return torch.unique(torch.cat([edges, edges.flip(0)], dim=1), dim=1)


def gold_group(edges: torch.Tensor, gold: list[bool]) -> str:
    """Same grouping as scripts/connectivity.py, on the k=3 graph."""
    linked, any_link = defaultdict(set), False
    for a, b in edges.t().tolist():
        if gold[a] and gold[b]:
            linked[a].add(b)
            any_link = True
    nodes = [i for i, g in enumerate(gold) if g]
    seen, stack = {nodes[0]}, [nodes[0]]
    while stack:
        for b in linked[stack.pop()] - seen:
            seen.add(b)
            stack.append(b)
    return "all linked" if len(seen) == len(nodes) else "some linked" if any_link else "none linked"


def prepare() -> None:
    """Copy what the experiments need out of the run folder, checking every question lines up."""
    from datasets import load_from_disk

    from gnn_rerank import hybrid_scores
    from gnn_rerank.graph import row_hash

    ds = load_from_disk(str(SOURCE / "prepared" / "musique" / "data"))
    (OUT / "cache").mkdir(parents=True, exist_ok=True)
    for split in ("train", "val", "dev"):
        rows = ds[split]
        emb = torch.load(SOURCE / "embeddings" / "gnn" / f"{split}.pt", map_location="cpu", weights_only=True)
        hashes = [row_hash(r) for r in rows]
        assert emb["question_ids"] == list(rows["question_id"]) and emb["row_hashes"] == hashes, split
        source = json.loads((SOURCE / "features" / f"{split}.meta.json").read_text())["source"]
        ce = hybrid_scores.load_scores(rows, SOURCE / "features" / f"{split}.jsonl", source=source)
        passages = F.normalize(emb["passages"].float(), dim=1)
        offsets = emb["offsets"].long()
        y, ce_all, groups = [], [], []
        for i, row in enumerate(rows):
            gold = [bool(p["is_supporting"]) for p in row["passages"]]
            a, b = int(offsets[i]), int(offsets[i + 1])
            assert b - a == len(gold)
            y += gold
            ce_all += ce.get(row)
            groups.append(gold_group(knn_edges(passages[a:b], 3), gold))
        torch.save({
            "question_ids": list(rows["question_id"]), "hops": list(rows["hops"]), "groups": groups,
            "questions": F.normalize(emb["questions"].float(), dim=1), "passages": passages.half(),
            "offsets": offsets, "y": torch.tensor(y, dtype=torch.float32), "ce": torch.tensor(ce_all, dtype=torch.float32),
        }, OUT / "cache" / f"{split}.pt")
        print(split, len(rows), "questions,", len(y), "passages")


def load_split(split: str, cfg: dict):
    """One PyG graph per question, holding only what this config uses."""
    from torch_geometric.data import Data

    c = torch.load(OUT / "cache" / f"{split}.pt", map_location="cpu", weights_only=True)
    passages = F.normalize(c["passages"].float(), dim=1)
    graphs = []
    for i in range(len(c["question_ids"])):
        a, b = int(c["offsets"][i]), int(c["offsets"][i + 1])
        p, ce = passages[a:b], c["ce"][a:b]
        cos = p @ c["questions"][i]
        z = (cos - cos.mean()) / cos.std().clamp_min(1e-6)
        if cfg["feat"] == "raw":
            cols = [p, cos[:, None]]
        elif cfg["feat"] == "cos":
            cols = [cos[:, None]]
        else:
            cols = [cos[:, None], (cos - cos.mean())[:, None], z[:, None], (cos - cos.max())[:, None]]
        if cfg.get("ce"):
            cols.append(ce[:, None])
        if cfg.get("ce") == 4:  # the cross-encoder score measured against the question's other passages
            cols += [(ce - ce.mean())[:, None], ((ce - ce.mean()) / ce.std().clamp_min(1e-6))[:, None], (ce - ce.max())[:, None]]
        edges = knn_edges(p, cfg["k"])
        g = Data(x=torch.cat(cols, dim=1), edge_index=edges, y=c["y"][a:b],
                 own={"cos": z, "ce": ce}.get(cfg.get("skip"), torch.zeros_like(cos)))
        if cfg.get("ew"):
            g.edge_attr = (p[edges[0]] * p[edges[1]]).sum(1, keepdim=True)
        graphs.append(g)
    return graphs, c


# ---------------------------------------------------------------- model

class Net(nn.Module):
    """The project's PassageGAT, with optional edge weights and an optional skip connection."""

    def __init__(self, in_dim: int, cfg: dict, hidden: int = 64, heads: int = 4, dropout: float = 0.1):
        super().__init__()
        from torch_geometric.nn import GATConv

        kw = dict(edge_dim=1, fill_value=1.0) if cfg.get("ew") else {}  # a passage's cosine with itself is 1
        self.first = GATConv(in_dim, hidden, heads=heads, dropout=dropout, **kw)
        self.drop = nn.Dropout(dropout)
        self.second = GATConv(hidden * heads, 1, heads=1, dropout=dropout, **kw)
        self.skip = bool(cfg.get("skip"))
        if self.skip:  # starts as exactly the passage's own score: gate g is 0
            self.a, self.b, self.g = (nn.Parameter(torch.tensor(v)) for v in (1.0, 0.0, 0.0))

    def forward(self, batch):
        e = getattr(batch, "edge_attr", None)
        h = self.drop(self.first(batch.x, batch.edge_index, e).relu())
        out = self.second(h, batch.edge_index, e).squeeze(-1)
        return self.a * batch.own + self.b + self.g * out if self.skip else out


# ---------------------------------------------------------------- scoring

def per_question(scores: torch.Tensor, cache: dict) -> list[dict]:
    """Same rule as gnn_rerank.eval: stable sort, best first; all_gold@5 and recall@5."""
    out = []
    off = cache["offsets"].tolist()
    s_all, y_all = scores.tolist(), cache["y"].tolist()
    for a, b in zip(off[:-1], off[1:]):
        s, y = s_all[a:b], y_all[a:b]
        top = sorted(range(b - a), key=lambda j: -s[j])[:5]
        found, n_gold = sum(y[j] for j in top), sum(y)
        out.append({"all_gold@5": float(found == n_gold), "recall@5": found / n_gold, "tied": len(set(s)) < len(s)})
    return out


def mean(values) -> float:
    values = list(values)
    return sum(values) / len(values) if values else float("nan")


def breakdown(per: list[dict], cache: dict) -> dict:
    hops, groups = cache["hops"], cache["groups"]
    res = {"all_gold@5": mean(q["all_gold@5"] for q in per), "recall@5": mean(q["recall@5"] for q in per),
           "tied": mean(q["tied"] for q in per)}
    for g in GROUPS:
        res[g] = mean(q["all_gold@5"] for q, gg in zip(per, groups) if gg == g)
    for h in sorted(set(hops)):
        res[f"{h} hops"] = mean(q["all_gold@5"] for q, hh in zip(per, hops) if hh == h)
    res["4 hops, all linked"] = mean(q["all_gold@5"] for q, hh, gg in zip(per, hops, groups) if hh == 4 and gg == "all linked")
    return res


@torch.inference_mode()
def predict(model, loader) -> torch.Tensor:
    model.eval()
    return torch.cat([model(batch).float() for batch in loader])


# ---------------------------------------------------------------- one run

def run(name: str, seed: int, epochs: int = 30) -> None:
    from torch_geometric.loader import DataLoader

    cfg = CONFIGS[name]
    out = OUT / name / f"seed{seed}"
    if (out / "result.json").exists():
        print("already done:", out)
        return
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(seed)
    train, _ = load_split("train", cfg)
    val, val_cache = load_split("val", cfg)
    dev, dev_cache = load_split("dev", cfg)
    model = Net(train[0].x.shape[1], cfg)
    loader = DataLoader(train, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))
    val_loader, dev_loader = DataLoader(val, batch_size=256), DataLoader(dev, batch_size=256)
    scalars = [p for n, p in model.named_parameters() if n in ("a", "b", "g")]
    rest = [p for n, p in model.named_parameters() if n not in ("a", "b", "g")]
    groups = [{"params": rest, "lr": 1e-3, "weight_decay": 1e-4}]
    if scalars:  # three single numbers: a faster rate, no decay
        groups.append({"params": scalars, "lr": 1e-2, "weight_decay": 0.0})
    opt = torch.optim.AdamW(groups)

    history, best, best_state = [], (-1.0, -1.0), None
    for epoch in range(1, epochs + 1):
        model.train()
        total, nodes = 0.0, 0
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(model(batch), batch.y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += loss.item() * batch.num_nodes
            nodes += batch.num_nodes
        per = per_question(predict(model, val_loader), val_cache)
        cand = (mean(q["all_gold@5"] for q in per), mean(q["recall@5"] for q in per))
        history.append({"epoch": epoch, "train_loss": total / nodes, "val_all_gold@5": cand[0], "val_recall@5": cand[1]})
        if cand > best:
            best, best_epoch = cand, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        print(f"{name} seed {seed} epoch {epoch:2d} loss {total / nodes:.4f} val {cand[0]:.3f} [{(time.time() - t0) / 60:.1f} min]", flush=True)

    model.load_state_dict(best_state)
    dev_scores = predict(model, dev_loader)
    torch.save({"scores": dev_scores, "state": best_state}, out / "best.pt")
    result = {
        "config": name, "settings": cfg, "seed": seed, "epochs": epochs, "best_epoch": best_epoch,
        "val_all_gold@5": best[0], "dev": breakdown(per_question(dev_scores, dev_cache), dev_cache),
        "skip_scalars": {k: float(best_state[k]) for k in ("a", "b", "g") if k in best_state},
        "parameters": sum(p.numel() for p in model.parameters()), "minutes": (time.time() - t0) / 60, "history": history,
    }
    (out / "result.json").write_text(json.dumps(result, indent=2))
    print(f"{name} seed {seed}: best epoch {best_epoch}, val {best[0]:.3f}, dev {result['dev']['all_gold@5']:.3f}", flush=True)


# ---------------------------------------------------------------- many runs, and the tables

def run_all(jobs: int, threads: int, names: list[str]) -> None:
    todo = [(n, s) for s in SEEDS for n in names if not (OUT / n / f"seed{s}" / "result.json").exists()]
    print(len(todo), "runs to do")
    env = {**os.environ, "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    running: list[tuple[subprocess.Popen, str, int]] = []
    while todo or running:
        while todo and len(running) < jobs:
            n, s = todo.pop(0)
            log = open(OUT / "logs" / f"{n}-seed{s}.log", "w")
            cmd = [sys.executable, "-u", __file__, "run", n, "--seed", str(s), "--threads", str(threads)]
            running.append((subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env), n, s))
        time.sleep(5)
        for item in list(running):
            if item[0].poll() is not None:
                running.remove(item)
                print(f"finished {item[1]} seed {item[2]} (exit {item[0].returncode})", flush=True)


def summary() -> None:
    dev = torch.load(OUT / "cache" / "dev.pt", map_location="cpu", weights_only=True)
    val = torch.load(OUT / "cache" / "val.pt", map_location="cpu", weights_only=True)

    def cosine(c):
        q = torch.repeat_interleave(c["questions"], c["offsets"].diff(), dim=0)
        return (F.normalize(c["passages"].float(), dim=1) * q).sum(1)

    cols = ("all_gold@5", "all linked", "some linked", "none linked", "4 hops, all linked", "tied")
    counts = {g: dev["groups"].count(g) for g in GROUPS}
    lines = [
        f"MuSiQue dev, {len(dev['hops'])} questions, all_gold@5. Mean over seeds, lowest to highest in brackets.",
        f"Questions: {counts['all linked']} all linked, {counts['some linked']} some linked, {counts['none linked']} none linked.",
        "",
        "| Model | Seeds | Val | Dev | All linked | Some linked | None linked | 4 hops, all linked | Tied scores | Epoch kept |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for label, scores_dev, scores_val in (("cosine (not trained)", cosine(dev), cosine(val)), ("cross-encoder (given)", dev["ce"], val["ce"])):
        r = breakdown(per_question(scores_dev, dev), dev)
        v = mean(q["all_gold@5"] for q in per_question(scores_val, val))
        lines.append(f"| {label} | | {v:.1%} | " + " | ".join(f"{r[c]:.1%}" for c in cols) + " | |")
    for name in CONFIGS:
        rs = [json.loads(p.read_text()) for p in sorted((OUT / name).glob("seed*/result.json"))]
        if not rs:
            continue

        def cell(values):
            values = list(values)
            return f"{mean(values):.1%}" + (f" [{min(values):.1%}, {max(values):.1%}]" if len(values) > 1 else "")

        lines.append(f"| {name} | {len(rs)} | {cell(r['val_all_gold@5'] for r in rs)} | " + " | ".join(cell(r["dev"][c] for r in rs) for c in cols)
                     + " | " + ", ".join(str(r["best_epoch"]) for r in rs) + " |")
    text = "\n".join(lines) + "\n"
    (OUT / "summary.md").write_text(text)
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    r = sub.add_parser("run")
    r.add_argument("config", choices=list(CONFIGS))
    r.add_argument("--seed", type=int, default=SEEDS[0])
    r.add_argument("--epochs", type=int, default=30)
    r.add_argument("--threads", type=int, default=3)
    a = sub.add_parser("all")
    a.add_argument("--jobs", type=int, default=4)
    a.add_argument("--threads", type=int, default=3)
    a.add_argument("--only", nargs="*", default=list(CONFIGS))
    sub.add_parser("summary")
    args = ap.parse_args()
    if args.cmd == "prepare":
        prepare()
    elif args.cmd == "run":
        torch.set_num_threads(args.threads)
        run(args.config, args.seed, args.epochs)
    elif args.cmd == "all":
        run_all(args.jobs, args.threads, args.only)
    else:
        summary()


if __name__ == "__main__":
    main()

"""Does the hybrid beat the cross-encoder once it trains on honest cross-encoder scores?

    uv run python experiments/honest_hybrid.py

The project's hybrid trains on cross-encoder scores for the questions the
cross-encoder itself trained on (right on 99.1% of them; 66.2% on dev). The
cross-encoder never saw the validation questions, so its scores there are
honest. Here the hybrid is fitted on half of validation and its epoch is
chosen on the other half. The halves share no gold passage.

Control: the same model, fitted on the same number of *training* questions
(leaked scores), epoch chosen on the same validation half. Any difference
between the two is the leak, not the smaller training set.

Not part of the project's results. Writes ideas-runs/musique/honest_hybrid.{json,md}.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import DataLoader

import ladder as L

VARIANTS = {
    "cos4 + CE": dict(feat="cos4", k=3, ew=True, ce=True, skip="ce"),
    "cos4 + CE4": dict(feat="cos4", k=3, ew=True, ce=4, skip="ce"),
}
SEEDS = (682, 683, 684, 685, 686)
EPOCHS = 150


def gold_groups(cache: dict) -> list[int]:
    """Questions that share a gold passage (same vector) get the same group id."""
    parent = list(range(len(cache["question_ids"])))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[bytes, int] = {}
    off = cache["offsets"].tolist()
    for q, (a, b) in enumerate(zip(off[:-1], off[1:])):
        for j in range(a, b):
            if cache["y"][j]:
                key = cache["passages"][j].numpy().tobytes()
                if key in seen:
                    parent[find(q)] = find(seen[key])
                else:
                    seen[key] = q
    return [find(q) for q in range(len(parent))]


def halves(groups: list[int], seed: int) -> tuple[list[int], list[int]]:
    members = defaultdict(list)
    for q, g in enumerate(groups):
        members[g].append(q)
    order = sorted(members)
    random.Random(seed).shuffle(order)
    fit: list[int] = []
    rest: list[int] = []
    for g in order:
        (fit if len(fit) < len(groups) / 2 else rest).extend(members[g])
    return fit, rest


def as_cache(graphs) -> dict:
    sizes = torch.tensor([0] + [g.num_nodes for g in graphs])
    return {"offsets": sizes.cumsum(0), "y": torch.cat([g.y for g in graphs])}


def fit_and_score(cfg, fit, select, dev, dev_cache, seed: int) -> dict:
    torch.manual_seed(seed)
    model = L.Net(fit[0].x.shape[1], cfg)
    loader = DataLoader(fit, batch_size=32, shuffle=True, generator=torch.Generator().manual_seed(seed))
    sel_loader, sel_cache = DataLoader(select, batch_size=512), as_cache(select)
    scalars = [p for n, p in model.named_parameters() if n in ("a", "b", "g")]
    rest = [p for n, p in model.named_parameters() if n not in ("a", "b", "g")]
    opt = torch.optim.AdamW([{"params": rest, "lr": 1e-3, "weight_decay": 1e-4}, {"params": scalars, "lr": 1e-2, "weight_decay": 0.0}])

    def select_score():
        per = L.per_question(L.predict(model, sel_loader), sel_cache)
        return L.mean(q["all_gold@5"] for q in per), L.mean(q["recall@5"] for q in per)

    best, best_epoch = select_score(), 0  # epoch 0: the cross-encoder ranking, untouched
    start = best[0]
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for batch in loader:
            opt.zero_grad(set_to_none=True)
            F.binary_cross_entropy_with_logits(model(batch), batch.y).backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        cand = select_score()
        if cand > best:
            best, best_epoch = cand, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    dev_scores = L.predict(model, DataLoader(dev, batch_size=512))
    return {"epoch": best_epoch, "select_start": start, "select_best": best[0],
            "dev": L.breakdown(L.per_question(dev_scores, dev_cache), dev_cache)}


def main() -> None:
    torch.set_num_threads(4)
    results = []
    for name, cfg in VARIANTS.items():
        train, _ = L.load_split("train", cfg)
        val, val_cache = L.load_split("val", cfg)
        dev, dev_cache = L.load_split("dev", cfg)
        groups = gold_groups(val_cache)
        for seed in SEEDS:
            fit_idx, sel_idx = halves(groups, seed)
            select = [val[i] for i in sel_idx]
            honest = [val[i] for i in fit_idx]
            leaky = [train[i] for i in random.Random(seed).sample(range(len(train)), len(fit_idx))]
            for kind, fit in (("honest (half of val)", honest), ("leaked (same number from train)", leaky)):
                r = fit_and_score(cfg, fit, select, dev, dev_cache, seed)
                results.append({"variant": name, "scores": kind, "seed": seed, "fit_questions": len(fit), "select_questions": len(select), **r})
                print(f"{name:11s} {kind:32s} seed {seed} fit {len(fit)} select {len(select)} epoch {r['epoch']:3d} "
                      f"select {r['select_start']:.3f}->{r['select_best']:.3f} dev {r['dev']['all_gold@5']:.3f}", flush=True)
    (L.OUT / "honest_hybrid.json").write_text(json.dumps(results, indent=2))

    dev_cache = torch.load(L.OUT / "cache" / "dev.pt", map_location="cpu", weights_only=True)
    ce = L.breakdown(L.per_question(dev_cache["ce"], dev_cache), dev_cache)
    cols = ("all_gold@5", "all linked", "some linked", "none linked", "4 hops, all linked")
    lines = ["| Hybrid inputs | Cross-encoder scores it trained on | Runs | Dev | All linked | Some linked | None linked | 4 hops, all linked | Runs above the cross-encoder |",
             "|---|---|---|---|---|---|---|---|---|",
             "| (cross-encoder alone) | | | " + " | ".join(f"{ce[c]:.1%}" for c in cols) + " | |"]
    for name in VARIANTS:
        for kind in ("honest (half of val)", "leaked (same number from train)"):
            rs = [r for r in results if r["variant"] == name and r["scores"] == kind]
            cells = []
            for c in cols:
                v = [r["dev"][c] for r in rs]
                cells.append(f"{L.mean(v):.1%} [{min(v):.1%}, {max(v):.1%}]")
            above = sum(r["dev"]["all_gold@5"] > ce["all_gold@5"] for r in rs)
            lines.append(f"| {name} | {kind} | {len(rs)} | " + " | ".join(cells) + f" | {above} of {len(rs)} |")
    text = "\n".join(lines) + "\n"
    (L.OUT / "honest_hybrid.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()

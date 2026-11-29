"""Fast diagnostic on MuSiQue: bridge edge precision/connectivity & residual-query signal.

Reads runs/musique-full-v2 and runs/ladder-musique-v0/cache.

    uv run python experiments/diag_bridges.py
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import datasets
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "runs/musique-full-v2/prepared/musique/data"
CACHE_DIR = ROOT / "runs/ladder-musique-v0/cache"

PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")
TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "the", "of", "and", "in", "to", "a", "is", "was", "for", "on", "as", "by",
    "with", "at", "from", "that", "it", "an", "be", "are", "were", "this",
    "which", "or", "his", "her", "he", "she", "they", "their", "its", "has",
    "had", "have", "been", "not", "but", "also", "who", "into", "one", "two",
    "after", "before", "about", "between", "under", "over", "during", "first",
    "new", "other", "more", "most", "such", "than", "then", "when", "where",
}


def clean_title(title: str) -> str:
    """Strip trailing Wikipedia disambiguator like ' (album)'."""
    t = PAREN_RE.sub("", title).strip()
    return t if len(t) >= 3 else title.strip()


def title_mention_adj(passages: list[dict], strip_parens: bool = True) -> np.ndarray:
    """Directed N x N boolean matrix M where M[i, j] = 1 if passage i's text mentions title(j)."""
    n = len(passages)
    adj = np.zeros((n, n), dtype=bool)
    patterns = []
    for j, p in enumerate(passages):
        t = clean_title(p["title"]) if strip_parens else p["title"].strip()
        if len(t) < 3 or t.lower() in STOPWORDS:
            patterns.append(None)
        else:
            # Word-boundary match so 'Iran' doesn't match 'Uranium' or 'A' doesn't match everything
            patterns.append(re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)", re.IGNORECASE))
    texts = [p["text"] for p in passages]
    for i, txt in enumerate(texts):
        for j, pat in enumerate(patterns):
            if i != j and pat is not None and pat.search(txt):
                adj[i, j] = True
    return adj


def tfidf_sim_matrix(passages: list[dict]) -> np.ndarray:
    """Within-question TF-IDF cosine similarity over (title + text)."""
    n = len(passages)
    docs = []
    df: Counter[str] = Counter()
    for p in passages:
        toks = [t for t in TOKEN_RE.findall((p["title"] + " " + p["text"]).lower())
                if len(t) >= 2 and t not in STOPWORDS]
        c = Counter(toks)
        docs.append(c)
        for tok in c:
            df[tok] += 1
    idf = {tok: math.log((n + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}
    vecs = []
    norms = np.zeros(n, dtype=np.float64)
    for i, c in enumerate(docs):
        w = {tok: (1.0 + math.log(cnt)) * idf[tok] for tok, cnt in c.items()}
        vecs.append(w)
        norms[i] = math.sqrt(sum(v * v for v in w.values())) + 1e-12
    sim = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        for j in range(i + 1, n):
            dot = sum(v * vecs[j].get(tok, 0.0) for tok, v in vecs[i].items())
            val = dot / (norms[i] * norms[j])
            sim[i, j] = sim[j, i] = val
    return sim


def knn_undirected(sim: np.ndarray, k: int) -> np.ndarray:
    """Symmetrized top-k adjacency (no self-loops)."""
    n = sim.shape[0]
    s = sim.copy()
    np.fill_diagonal(s, -np.inf)
    adj = np.zeros((n, n), dtype=bool)
    kk = min(k, max(0, n - 1))
    if kk == 0:
        return adj
    top = np.argsort(-s, axis=1, kind="stable")[:, :kk]
    for i in range(n):
        for j in top[i]:
            adj[i, j] = True
            adj[j, i] = True
    return adj


def gold_connectivity(adj_undir: np.ndarray, gold_idx: list[int]) -> str:
    """all / some / none linked among gold passages."""
    if len(gold_idx) <= 1:
        return "all"
    gset = set(gold_idx)
    any_link = False
    nbrs = defaultdict(set)
    for a in gold_idx:
        for b in gold_idx:
            if a != b and adj_undir[a, b]:
                nbrs[a].add(b)
                any_link = True
    seen = {gold_idx[0]}
    stack = [gold_idx[0]]
    while stack:
        u = stack.pop()
        for v in nbrs[u] - seen:
            seen.add(v)
            stack.append(v)
    if len(seen) == len(gset):
        return "all"
    return "some" if any_link else "none"


def auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact AUROC via rank sum."""
    pos = labels.astype(bool)
    n_pos = int(pos.sum())
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    # Handle ties with average ranks
    sorted_s = scores[order]
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos = ranks[pos].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def eval_split(split_name: str, ds_split, cache: dict):
    assert len(ds_split) == len(cache["question_ids"])
    offsets = cache["offsets"].tolist()
    Q = cache["questions"].numpy()
    P = cache["passages"].numpy()
    Y = cache["y"].numpy().astype(bool)
    CE = cache["ce"].numpy()
    hops = cache["hops"]

    builder_names = [
        "BGE cosine k=3 (current)",
        "BGE cosine k=1",
        "Title mention (dir i->j)",
        "Title mention (undir i<->j)",
        "Title mention (raw, undir)",
        "TF-IDF cosine k=1 (undir)",
        "TF-IDF cosine k=2 (undir)",
        "Title (undir) U BGE k=1",
    ]
    stats = {
        name: {
            "edges": 0, "nodes": 0, "gg_edges": 0,
            "from_gold_edges": 0, "from_gold_gg": 0,
            "all": 0, "some": 0, "none": 0,
            "h4_n": 0, "h4_all": 0,
            "ce_miss_total": 0, "ce_miss_from_top5_gold": 0, "ce_miss_from_top5_any": 0,
            "top5_out_edges": 0, "top5_out_hit_ce_miss_gold": 0,
        }
        for name in builder_names
    }

    # Feature arrays for AUROC on non-top5 passages (CE setting) and non-top5 (Cosine setting)
    ce_feats = defaultdict(list)
    ce_labels = []
    cos_feats = defaultdict(list)
    cos_labels = []

    # Store per-question signals for quick 1-param bonus check
    per_q = []

    for q_idx in range(len(ds_split)):
        row = ds_split[q_idx]
        assert row["question_id"] == cache["question_ids"][q_idx]
        a, b = offsets[q_idx], offsets[q_idx + 1]
        n = b - a
        passages = row["passages"]
        assert len(passages) == n

        q_vec = Q[q_idx]
        p_vecs = P[a:b]
        gold = Y[a:b]
        ce = CE[a:b]
        q_cos = p_vecs @ q_vec
        p_sim = p_vecs @ p_vecs.T

        gold_idx = np.where(gold)[0].tolist()
        ce_top5 = set(np.argsort(-ce, kind="stable")[:5].tolist())
        cos_top5 = set(np.argsort(-q_cos, kind="stable")[:5].tolist())
        ce_miss_gold = [g for g in gold_idx if g not in ce_top5]

        t_dir = title_mention_adj(passages, strip_parens=True)
        t_undir = t_dir | t_dir.T
        t_raw = title_mention_adj(passages, strip_parens=False)
        t_raw_undir = t_raw | t_raw.T
        tf_sim = tfidf_sim_matrix(passages)

        adjs = {
            "BGE cosine k=3 (current)": knn_undirected(p_sim, 3),
            "BGE cosine k=1": knn_undirected(p_sim, 1),
            "Title mention (dir i->j)": t_dir,
            "Title mention (undir i<->j)": t_undir,
            "Title mention (raw, undir)": t_raw_undir,
            "TF-IDF cosine k=1 (undir)": knn_undirected(tf_sim, 1),
            "TF-IDF cosine k=2 (undir)": knn_undirected(tf_sim, 2),
            "Title (undir) U BGE k=1": t_undir | knn_undirected(p_sim, 1),
        }

        for name, adj in adjs.items():
            st = stats[name]
            st["nodes"] += n
            st["edges"] += int(adj.sum())
            gg = adj & np.outer(gold, gold)
            st["gg_edges"] += int(gg.sum())
            # Edges leaving a gold node
            from_gold = adj[gold, :]
            st["from_gold_edges"] += int(from_gold.sum())
            st["from_gold_gg"] += int(from_gold[:, gold].sum())

            adj_u = adj | adj.T
            grp = gold_connectivity(adj_u, gold_idx)
            st[grp] += 1
            if hops[q_idx] == 4:
                st["h4_n"] += 1
                if grp == "all":
                    st["h4_all"] += 1

            # CE-miss recovery analysis
            top5_gold = [i for i in ce_top5 if gold[i]]
            top5_list = list(ce_top5)
            st["ce_miss_total"] += len(ce_miss_gold)
            for g in ce_miss_gold:
                if any(adj[i, g] for i in top5_gold):
                    st["ce_miss_from_top5_gold"] += 1
                if any(adj[i, g] for i in top5_list):
                    st["ce_miss_from_top5_any"] += 1
            # Precision of edges from CE top-5 to non-top5 passages
            non_top5 = [j for j in range(n) if j not in ce_top5]
            for i in top5_list:
                for j in non_top5:
                    if adj[i, j]:
                        st["top5_out_edges"] += 1
                        if gold[j]:
                            st["top5_out_hit_ce_miss_gold"] += 1

        # Residual query vectors (orthogonal to top-1 CE or top-1 cosine passage)
        top1_ce = int(np.argmax(ce))
        top1_cos = int(np.argmax(q_cos))
        q_perp_ce = q_vec - float(q_vec @ p_vecs[top1_ce]) * p_vecs[top1_ce]
        q_perp_ce /= (np.linalg.norm(q_perp_ce) + 1e-12)
        q_perp_cos = q_vec - float(q_vec @ p_vecs[top1_cos]) * p_vecs[top1_cos]
        q_perp_cos /= (np.linalg.norm(q_perp_cos) + 1e-12)
        cos_perp_ce = p_vecs @ q_perp_ce
        cos_perp_cos = p_vecs @ q_perp_cos

        # Collect AUROC features over non-top5 candidates (CE setting)
        top5_list = list(ce_top5)
        for j in range(n):
            if j in ce_top5:
                continue
            ce_labels.append(int(gold[j]))
            ce_feats["ce_score"].append(float(ce[j]))
            ce_feats["cos(q, p)"].append(float(q_cos[j]))
            ce_feats["cos(q_perp_top1CE, p)"].append(float(cos_perp_ce[j]))
            ce_feats["max_cos_to_CEtop5"].append(float(max(p_sim[i, j] for i in top5_list)))
            ce_feats["max_tfidf_to_CEtop5"].append(float(max(tf_sim[i, j] for i in top5_list)))
            ce_feats["title_dir(CEtop5 -> j)"].append(float(any(t_dir[i, j] for i in top5_list)))
            ce_feats["title_rev(j -> CEtop5)"].append(float(any(t_dir[j, i] for i in top5_list)))
            ce_feats["title_undir(CEtop5 <-> j)"].append(float(any(t_undir[i, j] for i in top5_list)))

        # Same over non-top5 candidates (Cosine-only setting, no CE)
        ctop5_list = list(cos_top5)
        for j in range(n):
            if j in cos_top5:
                continue
            cos_labels.append(int(gold[j]))
            cos_feats["cos(q, p)"].append(float(q_cos[j]))
            cos_feats["cos(q_perp_top1cos, p)"].append(float(cos_perp_cos[j]))
            cos_feats["max_cos_to_costop5"].append(float(max(p_sim[i, j] for i in ctop5_list)))
            cos_feats["max_tfidf_to_costop5"].append(float(max(tf_sim[i, j] for i in ctop5_list)))
            cos_feats["title_dir(costop5 -> j)"].append(float(any(t_dir[i, j] for i in ctop5_list)))
            cos_feats["title_rev(j -> costop5)"].append(float(any(t_dir[j, i] for i in ctop5_list)))
            cos_feats["title_undir(costop5 <-> j)"].append(float(any(t_undir[i, j] for i in ctop5_list)))

        per_q.append((gold, ce, q_cos, t_dir, t_undir, tf_sim, p_sim, hops[q_idx]))

    return stats, ce_feats, np.array(ce_labels), cos_feats, np.array(cos_labels), per_q


def eval_bonus(per_q, score_kind: str, mode: str, top_m: int, beta: float) -> float:
    """Zero-ML sanity check: base score + beta * bridge_from_top_m."""
    hits = 0
    for gold, ce, q_cos, t_dir, t_undir, tf_sim, p_sim, _ in per_q:
        base = ce.copy() if score_kind == "ce" else q_cos.copy()
        seeds = np.argsort(-base, kind="stable")[:top_m]
        bonus = np.zeros_like(base)
        if mode == "title_dir":
            for j in range(len(base)):
                if any(t_dir[i, j] for i in seeds):
                    bonus[j] = 1.0
        elif mode == "title_undir":
            for j in range(len(base)):
                if any(t_undir[i, j] for i in seeds):
                    bonus[j] = 1.0
        elif mode == "title_dir_weighted":
            # Weight by rank/softmax of seed passage
            s_vals = base[seeds]
            w = np.exp((s_vals - s_vals.max()) / (1.0 if score_kind == "ce" else 0.05))
            w /= w.sum()
            for j in range(len(base)):
                bonus[j] = sum(w[idx] for idx, i in enumerate(seeds) if t_dir[i, j])
        elif mode == "tfidf_max":
            for j in range(len(base)):
                bonus[j] = max((tf_sim[i, j] for i in seeds if i != j), default=0.0)
        elif mode == "bge_max":
            for j in range(len(base)):
                bonus[j] = max((p_sim[i, j] for i in seeds if i != j), default=0.0)
        scores = base + beta * bonus
        top5 = np.argsort(-scores, kind="stable")[:5]
        if gold[top5].sum() == gold.sum():
            hits += 1
    return 100.0 * hits / len(per_q)


def main():
    ds = datasets.load_from_disk(str(DATA_DIR))
    dev_cache = torch.load(CACHE_DIR / "dev.pt", weights_only=False)
    val_cache = torch.load(CACHE_DIR / "val.pt", weights_only=False)

    print("Running diagnostic on MuSiQue dev (2,417 questions)...")
    stats, ce_feats, ce_y, cos_feats, cos_y, dev_per_q = eval_split("dev", ds["dev"], dev_cache)

    print("\n=== 1. GRAPH BUILDERS ON MUSIQUE DEV ===")
    hdr = f"{'Builder':<28} {'Deg':>5} {'All GG%':>8} {'Gold->G%':>9} {'AllLink':>8} {'NoneLnk':>8} {'4hAll':>7} {'CEmissR':>8} {'Top5->G%':>9}"
    print(hdr)
    print("-" * len(hdr))
    for name, st in stats.items():
        deg = st["edges"] / st["nodes"]
        all_gg = 100.0 * st["gg_edges"] / max(1, st["edges"])
        fg_gg = 100.0 * st["from_gold_gg"] / max(1, st["from_gold_edges"])
        n_q = st["all"] + st["some"] + st["none"]
        all_l = 100.0 * st["all"] / n_q
        none_l = 100.0 * st["none"] / n_q
        h4_l = 100.0 * st["h4_all"] / max(1, st["h4_n"])
        miss_r = 100.0 * st["ce_miss_from_top5_gold"] / max(1, st["ce_miss_total"])
        t5_prec = 100.0 * st["top5_out_hit_ce_miss_gold"] / max(1, st["top5_out_edges"])
        print(f"{name:<28} {deg:5.2f} {all_gg:7.1f}% {fg_gg:8.1f}% {all_l:7.1f}% {none_l:7.1f}% {h4_l:6.1f}% {miss_r:7.1f}% {t5_prec:8.1f}%")

    print(f"\n=== 2A. SEPARATING CE-MISSED GOLD ({int(ce_y.sum())}) FROM NON-TOP5 DISTRACTORS ({len(ce_y)-int(ce_y.sum())}) ===")
    for k, vals in ce_feats.items():
        arr = np.array(vals)
        print(f"  {k:<28} AUROC = {auroc(arr, ce_y):.4f}   (mean gold={arr[ce_y==1].mean():.3f}, dist={arr[ce_y==0].mean():.3f})")

    print(f"\n=== 2B. SEPARATING COSINE-MISSED GOLD ({int(cos_y.sum())}) FROM NON-TOP5 DISTRACTORS ({len(cos_y)-int(cos_y.sum())}) ===")
    for k, vals in cos_feats.items():
        arr = np.array(vals)
        print(f"  {k:<28} AUROC = {auroc(arr, cos_y):.4f}   (mean gold={arr[cos_y==1].mean():.3f}, dist={arr[cos_y==0].mean():.3f})")

    print("\n=== 3. ZERO-ML 1-PARAM BRIDGE BONUS (TUNED ON VAL, EVALUATED ON DEV) ===")
    _, _, _, _, _, val_per_q = eval_split("val", ds["val"], val_cache)
    for score_kind, betas in [("ce", [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]), ("cos", [0.0, 0.02, 0.04, 0.06, 0.08, 0.12, 0.16, 0.25])]:
        base_val = eval_bonus(val_per_q, score_kind, "title_dir", 1, 0.0)
        base_dev = eval_bonus(dev_per_q, score_kind, "title_dir", 1, 0.0)
        print(f"\nBase {score_kind.upper()}: val = {base_val:.2f}%, dev = {base_dev:.2f}%")
        for mode in ["title_dir", "title_undir", "title_dir_weighted", "tfidf_max", "bge_max"]:
            best = (-1.0, None, None)
            for top_m in [1, 2, 3, 4]:
                for beta in betas:
                    v = eval_bonus(val_per_q, score_kind, mode, top_m, beta)
                    if v > best[0]:
                        best = (v, top_m, beta)
            d = eval_bonus(dev_per_q, score_kind, mode, best[1], best[2])
            print(f"  + {mode:<20} (top_m={best[1]}, beta={best[2]:<4}): val = {best[0]:.2f}% ({best[0]-base_val:+.2f}), dev = {d:.2f}% ({d-base_dev:+.2f})")


if __name__ == "__main__":
    main()

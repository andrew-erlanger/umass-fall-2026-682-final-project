"""BridgeGNN multi-seed experiment suite.

Tests architectural fixes to multi-hop passage reranking across MuSiQue, HotpotQA,
and 2WikiMultiHopQA without modifying the baseline run folders under runs/.

All outputs go under runs/bridge-gnn-v1/ (git-ignored).
Resumable: completed (stage, dataset, config, seed) runs are saved as JSON and skipped
on re-run. Regenerates REPORT.md after every stage.

Usage:
    # Full run (all 4 stages across MuSiQue, HotpotQA, 2Wiki):
    uv run python experiments/bridge_gnn.py all --jobs 4

    # Or stage-by-stage:
    uv run python experiments/bridge_gnn.py prepare --datasets musique
    uv run python experiments/bridge_gnn.py stage1 --jobs 4
    uv run python experiments/bridge_gnn.py stage2 --jobs 4
    uv run python experiments/bridge_gnn.py stage3 --jobs 4
    uv run python experiments/bridge_gnn.py stage4
    uv run python experiments/bridge_gnn.py report
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs" / "bridge-gnn-v1"
CACHE_DIR = OUT / "cache"
RUNS_DIR = OUT / "runs"
CKPT_DIR = OUT / "checkpoints"

DATASET_SOURCES = {
    "musique": {
        "run_dir": ROOT / "runs/musique-full-v2",
        "prep_name": "musique",
    },
    "hotpotqa": {
        "run_dir": ROOT / "runs/hotpotqa-full-v1",
        "prep_name": "hotpotqa",
    },
    "2wiki": {
        "run_dir": ROOT / "runs/2wiki-full-v1",
        "prep_name": "2wiki",
    },
}

# Edge channel indices in cached E tensor (Q, N, N, 8):
# 0: bge_cos
# 1: bge_row_z
# 2: bge_top1
# 3: bge_top3
# 4: title_dir  (passage i text mentions clean_title(j))
# 5: title_rev  (passage j text mentions clean_title(i))
# 6: tfidf_sim
# 7: cap_overlap (shared proper-noun / capitalized entity overlap)
EDGE_CHANNEL_SETS = {
    "bge_only": [0, 1, 2, 3],
    "bge_title": [0, 1, 2, 3, 4, 5],
    "bge_tfidf": [0, 1, 2, 3, 6],
    "full": [0, 1, 2, 3, 4, 5, 6, 7],
}

PAREN_RE = re.compile(r"\s*\([^)]*\)\s*$")
TOKEN_RE = re.compile(r"[a-z0-9]+")
CAP_SPAN_RE = re.compile(r"\b[A-Z][a-zA-Z0-9'-]+(?:\s+(?:of|the|in|on|for|and|de|la|du|van|von)?\s*[A-Z][a-zA-Z0-9'-]+)*\b")

STOPWORDS = {
    "the", "of", "and", "in", "to", "a", "is", "was", "for", "on", "as", "by",
    "with", "at", "from", "that", "it", "an", "be", "are", "were", "this",
    "which", "or", "his", "her", "he", "she", "they", "their", "its", "has",
    "had", "have", "been", "not", "but", "also", "who", "into", "one", "two",
    "after", "before", "about", "between", "under", "over", "during", "first",
    "new", "other", "more", "most", "such", "than", "then", "when", "where",
    "there", "these", "those", "some", "many", "both", "each", "while", "only",
    "january", "february", "march", "april", "may", "june", "july", "august",
    "september", "october", "november", "december", "monday", "tuesday",
    "wednesday", "thursday", "friday", "saturday", "sunday",
}


# ---------------------------------------------------------------------------
# Text & graph feature extraction (used during prepare)
# ---------------------------------------------------------------------------

def clean_title(title: str) -> str:
    t = PAREN_RE.sub("", title).strip()
    return t if len(t) >= 3 else title.strip()


def extract_cap_entities(title: str, text: str) -> set[str]:
    """Extract normalized capitalized entity spans (proper nouns) from title + text."""
    ents: set[str] = set()
    ct = clean_title(title).lower()
    if len(ct) >= 3 and ct not in STOPWORDS:
        ents.add(ct)
    # Split into sentences so we can skip trivial sentence-initial single stopwords
    for span in CAP_SPAN_RE.findall(text):
        norm = " ".join(span.lower().split())
        if len(norm) >= 3 and norm not in STOPWORDS:
            ents.add(norm)
    return ents


def compute_text_features_chunk(chunk_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Worker function: compute directed title, TF-IDF, cap-entity overlap, and q-lexical features."""
    out = []
    for row in chunk_rows:
        question = row["question"]
        passages = row["passages"]
        n = len(passages)

        # 1. Directed title mentions (i -> j: text_i mentions clean_title_j) + q_title_hit
        patterns = []
        for p in passages:
            t = clean_title(p["title"])
            if len(t) < 3 or t.lower() in STOPWORDS:
                patterns.append(None)
            else:
                patterns.append(re.compile(r"(?<!\w)" + re.escape(t) + r"(?!\w)", re.IGNORECASE))

        title_dir = np.zeros((n, n), dtype=np.float32)
        q_title_hit = np.zeros(n, dtype=np.float32)
        for j, pat in enumerate(patterns):
            if pat is not None and pat.search(question):
                q_title_hit[j] = 1.0
        for i, p in enumerate(passages):
            txt = p["text"]
            for j, pat in enumerate(patterns):
                if i != j and pat is not None and pat.search(txt):
                    title_dir[i, j] = 1.0

        # 2. Within-question TF-IDF over (title + text) + q_tfidf
        docs: list[Counter[str]] = []
        df: Counter[str] = Counter()
        for p in passages:
            toks = [t for t in TOKEN_RE.findall((p["title"] + " " + p["text"]).lower())
                    if len(t) >= 2 and t not in STOPWORDS]
            c = Counter(toks)
            docs.append(c)
            for tok in c:
                df[tok] += 1
        q_toks = Counter(
            t for t in TOKEN_RE.findall(question.lower()) if len(t) >= 2 and t not in STOPWORDS
        )
        idf = {tok: math.log((n + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}

        vecs = []
        norms = np.zeros(n, dtype=np.float64)
        for i, c in enumerate(docs):
            w = {tok: (1.0 + math.log(cnt)) * idf[tok] for tok, cnt in c.items()}
            vecs.append(w)
            norms[i] = math.sqrt(sum(v * v for v in w.values())) + 1e-12

        q_w = {tok: (1.0 + math.log(cnt)) * idf.get(tok, math.log(n + 1) + 1.0) for tok, cnt in q_toks.items()}
        q_norm = math.sqrt(sum(v * v for v in q_w.values())) + 1e-12

        tfidf_sim = np.zeros((n, n), dtype=np.float32)
        q_tfidf = np.zeros(n, dtype=np.float32)
        for i in range(n):
            dot_q = sum(v * q_w.get(tok, 0.0) for tok, v in vecs[i].items())
            q_tfidf[i] = float(dot_q / (norms[i] * q_norm))
            for j in range(i + 1, n):
                dot = sum(v * vecs[j].get(tok, 0.0) for tok, v in vecs[i].items())
                val = float(dot / (norms[i] * norms[j]))
                tfidf_sim[i, j] = tfidf_sim[j, i] = val

        # 3. Shared capitalized entity overlap (IDF-weighted Jaccard / log-count)
        ent_sets = [extract_cap_entities(p["title"], p["text"]) for p in passages]
        ent_df: Counter[str] = Counter()
        for es in ent_sets:
            for e in es:
                ent_df[e] += 1
        cap_overlap = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            ei = ent_sets[i]
            if not ei:
                continue
            for j in range(i + 1, n):
                shared = ei & ent_sets[j]
                if shared:
                    # Weight rare shared entities much higher than entities appearing in all 20 passages
                    score = sum(math.log((n + 1) / (ent_df[e] + 1)) for e in shared)
                    norm_denom = math.sqrt(len(ei) * len(ent_sets[j])) + 1.0
                    val = float(min(1.0, score / norm_denom))
                    cap_overlap[i, j] = cap_overlap[j, i] = val

        # Gold passage fingerprints for leakage-free grouped splits
        gold_hashes = [
            hashlib.md5((p["title"].strip() + "\n" + p["text"][:200].strip()).encode("utf-8")).digest()
            for p in passages if p["is_supporting"]
        ]

        out.append({
            "title_dir": title_dir,
            "tfidf_sim": tfidf_sim,
            "cap_overlap": cap_overlap,
            "q_title_hit": q_title_hit,
            "q_tfidf": q_tfidf,
            "gold_hashes": gold_hashes,
        })
    return out


def gold_connectivity_k3(p_sim: np.ndarray, gold: np.ndarray) -> int:
    """Return 0='all linked', 1='some linked', 2='none linked' on symmetrized BGE k=3 graph."""
    n = p_sim.shape[0]
    k = min(3, max(0, n - 1))
    s = p_sim.copy()
    np.fill_diagonal(s, -np.inf)
    adj = np.zeros((n, n), dtype=bool)
    if k > 0:
        top = np.argsort(-s, axis=1, kind="stable")[:, :k]
        for i in range(n):
            for j in top[i]:
                adj[i, j] = True
                adj[j, i] = True
    gold_idx = np.where(gold > 0.5)[0].tolist()
    if len(gold_idx) <= 1:
        return 0
    nbrs = defaultdict(set)
    any_link = False
    for a in gold_idx:
        for b in gold_idx:
            if a != b and adj[a, b]:
                nbrs[a].add(b)
                any_link = True
    seen = {gold_idx[0]}
    stack = [gold_idx[0]]
    while stack:
        u = stack.pop()
        for v in nbrs[u] - seen:
            seen.add(v)
            stack.append(v)
    if len(seen) == len(gold_idx):
        return 0
    return 1 if any_link else 2


def compute_gold_groups(gold_hashes_list: list[list[bytes]]) -> list[int]:
    """Union-find connected components of questions sharing any gold passage."""
    n_q = len(gold_hashes_list)
    parent = list(range(n_q))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen: dict[bytes, int] = {}
    for q, hashes in enumerate(gold_hashes_list):
        for h in hashes:
            if h in seen:
                parent[find(q)] = find(seen[h])
            else:
                seen[h] = q
    return [find(q) for q in range(n_q)]


def prepare_dataset(dataset_name: str, workers: int = 8) -> None:
    from datasets import load_from_disk
    from gnn_rerank import hybrid_scores
    from gnn_rerank.graph import row_hash

    cfg = DATASET_SOURCES[dataset_name]
    run_dir = cfg["run_dir"]
    prep_name = cfg["prep_name"]
    out_dir = CACHE_DIR / dataset_name
    out_dir.mkdir(parents=True, exist_ok=True)

    # Check if already cached
    if all((out_dir / f"{s}.pt").exists() for s in ("train", "val", "dev")):
        print(f"[prepare] {dataset_name}: cache already exists in {out_dir}, skipping.")
        return

    t0 = time.time()
    print(f"[prepare] {dataset_name}: loading prepared dataset from {run_dir}...", flush=True)
    ds = load_from_disk(str(run_dir / "prepared" / prep_name / "data"))

    max_n = max(max(len(r["passages"]) for r in ds[s]) for s in ("train", "val", "dev"))
    print(f"[prepare] {dataset_name}: max passages per question = {max_n}", flush=True)

    for split in ("train", "val", "dev"):
        out_path = out_dir / f"{split}.pt"
        if out_path.exists():
            print(f"  {split}: already cached.", flush=True)
            continue
        ts = time.time()
        rows = ds[split]
        n_q = len(rows)

        # Load embeddings & CE scores and verify alignment
        emb = torch.load(run_dir / "embeddings" / "gnn" / f"{split}.pt", map_location="cpu", weights_only=True)
        q_ids = list(rows["question_id"])
        assert emb["question_ids"] == q_ids, f"{dataset_name}/{split} question_id mismatch"
        # Spot-check row hashes (or full check)
        hashes = [row_hash(r) for r in rows]
        assert emb["row_hashes"] == hashes, f"{dataset_name}/{split} row_hash mismatch"

        source = json.loads((run_dir / "features" / f"{split}.meta.json").read_text())["source"]
        ce_store = hybrid_scores.load_scores(rows, run_dir / "features" / f"{split}.jsonl", source=source)

        Q_emb = F.normalize(emb["questions"].float(), dim=1)
        P_emb = F.normalize(emb["passages"].float(), dim=1)
        offsets = emb["offsets"].long().tolist()

        # Parallel text feature extraction in chunks
        light_rows = [{"question": r["question"], "passages": r["passages"]} for r in rows]
        chunk_size = max(1, (n_q + workers * 4 - 1) // (workers * 4))
        chunks = [light_rows[i : i + chunk_size] for i in range(0, n_q, chunk_size)]
        text_feats: list[dict[str, Any]] = []
        if workers > 1 and len(chunks) > 1:
            with ProcessPoolExecutor(max_workers=workers) as ex:
                for res in ex.map(compute_text_features_chunk, chunks):
                    text_feats.extend(res)
        else:
            for ch in chunks:
                text_feats.extend(compute_text_features_chunk(ch))
        assert len(text_feats) == n_q

        # Allocate compact padded tensors
        mask = torch.zeros((n_q, max_n), dtype=torch.bool)
        y = torch.zeros((n_q, max_n), dtype=torch.float32)
        q_cos = torch.zeros((n_q, max_n), dtype=torch.float32)
        ce = torch.zeros((n_q, max_n), dtype=torch.float32)
        q_title_hit = torch.zeros((n_q, max_n), dtype=torch.float32)
        q_tfidf = torch.zeros((n_q, max_n), dtype=torch.float32)
        edges = torch.zeros((n_q, max_n, max_n, 8), dtype=torch.float16)
        hops = torch.tensor(list(rows["hops"]), dtype=torch.int16)
        k3_groups = torch.zeros(n_q, dtype=torch.int8)
        gold_hashes_all: list[list[bytes]] = []

        for q in range(n_q):
            a, b = offsets[q], offsets[q + 1]
            n = b - a
            row = rows[q]
            p_vecs = P_emb[a:b]
            q_vec = Q_emb[q]
            cos_q = (p_vecs @ q_vec).numpy()
            p_sim = (p_vecs @ p_vecs.T).numpy()
            np.fill_diagonal(p_sim, 0.0)

            gold_arr = np.array([1.0 if p["is_supporting"] else 0.0 for p in row["passages"]], dtype=np.float32)
            ce_arr = np.array(ce_store.get(row), dtype=np.float32)
            assert len(gold_arr) == n and len(ce_arr) == n

            # Row-wise z-score & top-1/top-3 indicators for BGE p_sim (excluding diagonal)
            p_row_z = np.zeros((n, n), dtype=np.float32)
            bge_top1 = np.zeros((n, n), dtype=np.float32)
            bge_top3 = np.zeros((n, n), dtype=np.float32)
            if n > 1:
                s_nd = p_sim.copy()
                np.fill_diagonal(s_nd, -np.inf)
                order = np.argsort(-s_nd, axis=1, kind="stable")
                for i in range(n):
                    off_vals = np.delete(p_sim[i], i)
                    mu = float(off_vals.mean())
                    sd = max(float(off_vals.std()), 1e-6)
                    p_row_z[i] = (p_sim[i] - mu) / sd
                    p_row_z[i, i] = 0.0
                    bge_top1[i, order[i, 0]] = 1.0
                    for j in order[i, : min(3, n - 1)]:
                        bge_top3[i, j] = 1.0

            tf = text_feats[q]
            t_dir = tf["title_dir"]

            mask[q, :n] = True
            y[q, :n] = torch.from_numpy(gold_arr)
            q_cos[q, :n] = torch.from_numpy(cos_q)
            ce[q, :n] = torch.from_numpy(ce_arr)
            q_title_hit[q, :n] = torch.from_numpy(tf["q_title_hit"])
            q_tfidf[q, :n] = torch.from_numpy(tf["q_tfidf"])

            e_mat = np.stack(
                [p_sim, p_row_z, bge_top1, bge_top3, t_dir, t_dir.T, tf["tfidf_sim"], tf["cap_overlap"]],
                axis=-1,
            ).astype(np.float16)
            edges[q, :n, :n, :] = torch.from_numpy(e_mat)
            k3_groups[q] = gold_connectivity_k3(p_sim, gold_arr)
            gold_hashes_all.append(tf["gold_hashes"])

        gold_groups = torch.tensor(compute_gold_groups(gold_hashes_all), dtype=torch.int32)
        payload = {
            "dataset": dataset_name,
            "split": split,
            "max_n": max_n,
            "mask": mask,
            "y": y,
            "q_cos": q_cos,
            "ce": ce,
            "q_title_hit": q_title_hit,
            "q_tfidf": q_tfidf,
            "edges": edges,
            "hops": hops,
            "k3_groups": k3_groups,
            "gold_groups": gold_groups,
        }
        torch.save(payload, out_path)
        size_mb = out_path.stat().st_size / (1024 * 1024)
        print(f"  {dataset_name}/{split}: {n_q} questions cached ({size_mb:.1f} MB) in {time.time()-ts:.1f}s", flush=True)

        # Free large embeddings immediately
        del emb, Q_emb, P_emb, text_feats, payload

    print(f"[prepare] {dataset_name}: done in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Feature assembly & batching
# ---------------------------------------------------------------------------

def within_q_stats(vals: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (raw, centered, z_score, gap_from_max) per question, masked positions = 0."""
    m = mask.float()
    cnt = m.sum(dim=1, keepdim=True).clamp_min(1.0)
    mean = (vals * m).sum(dim=1, keepdim=True) / cnt
    centered = (vals - mean) * m
    var = ((centered ** 2) * m).sum(dim=1, keepdim=True) / cnt
    z = centered / var.sqrt().clamp_min(1e-6)
    vmax = vals.masked_fill(~mask, -1e9).max(dim=1, keepdim=True).values
    gap = (vals - vmax) * m
    return vals * m, centered, z, gap


def build_tensors(cache: dict[str, Any], cfg: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Assemble node_x, own, edge_e, adj_mask for a specific model configuration."""
    mask = cache["mask"]
    n_q, n = mask.shape
    cols: list[torch.Tensor] = []

    use_ce = bool(cfg.get("use_ce", False))
    use_qblind = bool(cfg.get("qblind", False))
    use_qcos = bool(cfg.get("use_qcos", (not use_ce) and (not use_qblind)))
    use_qlex = bool(cfg.get("use_qlex", False))

    q_raw, q_c, q_z, q_gap = within_q_stats(cache["q_cos"], mask)
    ce_raw, ce_c, ce_z, ce_gap = within_q_stats(cache["ce"], mask)

    if use_qblind:
        # Question-blind control: constant 1.0 feature per valid passage, own=0.0
        cols.append(mask.float())
        own = torch.zeros_like(q_z)
    else:
        if use_qcos:
            cols.extend([q_raw, q_c, q_z, q_gap])
        if use_ce:
            cols.extend([ce_raw, ce_c, ce_z, ce_gap])
        if use_qlex:
            qt = cache["q_title_hit"] * mask.float()
            qf_raw, _, qf_z, _ = within_q_stats(cache["q_tfidf"], mask)
            cols.extend([qt, qf_raw, qf_z])
        own = ce_raw if use_ce else q_z

    node_x = torch.stack(cols, dim=-1)  # (Q, N, D_in)

    ch_idx = EDGE_CHANNEL_SETS[cfg["edge_set"]]
    edge_e = cache["edges"][..., ch_idx].float()  # (Q, N, N, E_in)

    # Valid directed non-self pairs
    valid_pair = mask[:, :, None] & mask[:, None, :]
    eye = torch.eye(n, dtype=torch.bool)[None, :, :]
    adj_mask = valid_pair & (~eye)

    sparsity = cfg.get("sparsity", "dense")
    if sparsity == "k3":
        # Symmetrized BGE k=3 mask (channel 3 is bge_top3)
        b3 = cache["edges"][..., 3] > 0.5
        adj_mask = adj_mask & (b3 | b3.transpose(1, 2))
    elif sparsity == "k1_title":
        # Symmetrized BGE k=1 union directed/reverse title mentions
        b1 = cache["edges"][..., 2] > 0.5
        t_dir = cache["edges"][..., 4] > 0.5
        t_rev = cache["edges"][..., 5] > 0.5
        adj_mask = adj_mask & (b1 | b1.transpose(1, 2) | t_dir | t_rev)

    # Zero out edge features outside adj_mask
    edge_e = edge_e * adj_mask.unsqueeze(-1).float()

    return {
        "node_x": node_x,
        "own": own,
        "edge_e": edge_e,
        "adj_mask": adj_mask,
        "mask": mask,
        "y": cache["y"],
        "hops": cache["hops"],
        "k3_groups": cache["k3_groups"],
        "gold_groups": cache["gold_groups"],
    }


def grouped_val_halves(gold_groups: torch.Tensor, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Split indices into two halves sharing zero gold passages (exact honest_hybrid protocol)."""
    members: dict[int, list[int]] = defaultdict(list)
    for q, g in enumerate(gold_groups.tolist()):
        members[g].append(q)
    order = sorted(members.keys())
    random.Random(seed).shuffle(order)
    fit, select = [], []
    half = len(gold_groups) / 2.0
    for g in order:
        if len(fit) < half:
            fit.extend(members[g])
        else:
            select.extend(members[g])
    return torch.tensor(fit, dtype=torch.long), torch.tensor(select, dtype=torch.long)


def slice_batch(data: dict[str, torch.Tensor], idx: torch.Tensor) -> dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in data.items()}


# ---------------------------------------------------------------------------
# Models: BridgeGNN & LinearBridge control
# ---------------------------------------------------------------------------

class BridgeLayer(nn.Module):
    """One dense directed edge-gated message passing layer with configurable aggregation."""

    def __init__(self, hidden: int, edge_dim: int, agg: str = "max", dropout: float = 0.1):
        super().__init__()
        self.agg = agg
        self.hidden = hidden
        self.src_gate = nn.Linear(hidden, 1)
        self.msg_src = nn.Linear(hidden, hidden)
        self.msg_dst = nn.Linear(hidden, hidden)
        self.edge_proj = nn.Sequential(
            nn.Linear(edge_dim, hidden),
            nn.GELU(),
            nn.Linear(hidden, hidden),
        )
        if agg == "attn":
            self.heads = 4
            assert hidden % self.heads == 0
            self.attn_score = nn.Linear(hidden, self.heads)
            self.val_proj = nn.Linear(hidden, hidden)
        elif agg == "lse":
            self.log_tau = nn.Parameter(torch.tensor(0.0))  # softplus(0)+0.15 ≈ 0.84
        self.upd = nn.Sequential(
            nn.Linear(hidden * 2, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
        )
        self.norm = nn.LayerNorm(hidden)
        self.drop = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_e: torch.Tensor, adj_mask: torch.Tensor) -> torch.Tensor:
        # h: (B, N, H), edge_e: (B, N, N, E), adj_mask: (B, N, N) where [b, i, j] is edge i -> j
        B, N, H = h.shape
        has_in = adj_mask.any(dim=1, keepdim=False)  # (B, N)

        s_gate = torch.sigmoid(self.src_gate(h))  # (B, N, 1)
        e_h = self.edge_proj(edge_e)  # (B, N, N, H)
        pair_raw = self.msg_src(h)[:, :, None, :] + self.msg_dst(h)[:, None, :, :] + e_h

        if self.agg == "max":
            msg = F.gelu(pair_raw) * s_gate[:, :, None, :]
            masked = msg.masked_fill(~adj_mask[..., None], -1e4)
            agg_j = masked.max(dim=1).values
            agg_j = agg_j * has_in.unsqueeze(-1).float()
        elif self.agg == "lse":
            # Degree-invariant Boltzmann smooth-max: sum_i softmax(msg / tau) * msg
            msg = F.gelu(pair_raw) * s_gate[:, :, None, :]
            tau = F.softplus(self.log_tau) + 0.15
            logits = (msg / tau).masked_fill(~adj_mask[..., None], -1e4)
            w = torch.softmax(logits, dim=1)
            w = w * adj_mask[..., None].float()
            agg_j = (w * msg).sum(dim=1)
            agg_j = agg_j * has_in.unsqueeze(-1).float()
        elif self.agg == "mean":
            msg = F.gelu(pair_raw) * s_gate[:, :, None, :]
            msg = msg * adj_mask[..., None].float()
            deg = adj_mask.float().sum(dim=1, keepdim=False).clamp_min(1.0)
            agg_j = msg.sum(dim=1) / deg.unsqueeze(-1)
            agg_j = agg_j * has_in.unsqueeze(-1).float()
        elif self.agg == "attn":
            # Dense edge-biased GATv2-style multi-head attention (convex combination over sources i -> j)
            scores = self.attn_score(torch.tanh(pair_raw))  # (B, N, N, heads)
            scores = scores.masked_fill(~adj_mask[..., None], -1e4)
            alpha = torch.softmax(scores, dim=1)  # softmax over source i
            alpha = alpha * adj_mask[..., None].float()
            alpha = self.drop(alpha)
            val = self.val_proj(F.gelu(pair_raw)).view(B, N, N, self.heads, H // self.heads)
            agg_j = (alpha.unsqueeze(-1) * val).sum(dim=1).reshape(B, N, H)
            agg_j = agg_j * has_in.unsqueeze(-1).float()
        else:
            raise ValueError(f"Unknown agg: {self.agg}")

        h_new = self.norm(h + self.upd(torch.cat([h, agg_j], dim=-1)))
        return h_new


class BridgeGNN(nn.Module):
    """Compact dense directed edge-gated reranker with zero-initialized score skip connection."""

    def __init__(
        self,
        in_dim: int,
        edge_dim: int,
        hidden: int = 32,
        layers: int = 3,
        agg: str = "max",
        readout: str = "signed",
        dropout: float = 0.1,
    ):
        super().__init__()
        self.readout = readout
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.GELU(),
            nn.LayerNorm(hidden),
        )
        self.layers = nn.ModuleList(
            [BridgeLayer(hidden, edge_dim, agg=agg, dropout=dropout) for _ in range(layers)]
        )
        self.head = nn.Linear(hidden, 1)
        self.skip_scale = nn.Parameter(torch.tensor(1.0))
        self.skip_bias = nn.Parameter(torch.tensor(0.0))
        if readout == "nonneg":
            # Starts near zero positive boost (softplus(-3.5) ≈ 0.03)
            self.graph_gate = nn.Parameter(torch.tensor(-3.5))
        else:
            # Starts at exact 0.0 -> epoch 0 is literally the exact baseline!
            self.graph_gate = nn.Parameter(torch.tensor(0.0))

    def forward(
        self,
        node_x: torch.Tensor,
        own: torch.Tensor,
        edge_e: torch.Tensor,
        adj_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.in_proj(node_x)
        for layer in self.layers:
            h = layer(h, edge_e, adj_mask)
        delta = self.head(h).squeeze(-1)
        if self.readout == "nonneg":
            boost = F.softplus(self.graph_gate) * F.softplus(delta - 1.0)
            return self.skip_scale * own + self.skip_bias + boost
        return self.skip_scale * own + self.skip_bias + self.graph_gate * delta


class LinearBridge(nn.Module):
    """Tiny 1-hop linear bridge control (~10 params): own + sum_c w_c * max_i (seed_weight_i * edge_c[i,j])."""

    def __init__(self, edge_dim: int):
        super().__init__()
        self.skip_scale = nn.Parameter(torch.tensor(1.0))
        self.skip_bias = nn.Parameter(torch.tensor(0.0))
        self.log_temp = nn.Parameter(torch.tensor(0.0))
        self.w_max = nn.Parameter(torch.zeros(edge_dim))
        self.w_sum = nn.Parameter(torch.zeros(edge_dim))

    def forward(
        self,
        node_x: torch.Tensor,
        own: torch.Tensor,
        edge_e: torch.Tensor,
        adj_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Infer valid nodes from adj_mask (any incident edge)
        mask = adj_mask.any(dim=1) | adj_mask.any(dim=2)
        tau = F.softplus(self.log_temp) + 0.1
        # Soft seed weights from passage's own score
        seed_w = torch.softmax(own.masked_fill(~mask, -1e4) / tau, dim=-1) * mask.float()  # (B, N)
        # Weighted incoming edge signal from source i -> target j
        weighted = seed_w[:, :, None, None] * edge_e * adj_mask[..., None].float()  # (B, N, N, E)
        e_max = weighted.max(dim=1).values  # (B, N, E)
        e_sum = weighted.sum(dim=1)  # (B, N, E)
        boost = (e_max * self.w_max).sum(dim=-1) + (e_sum * self.w_sum).sum(dim=-1)
        return self.skip_scale * own + self.skip_bias + boost


# ---------------------------------------------------------------------------
# Ranking losses
# ---------------------------------------------------------------------------

def compute_loss(logits: torch.Tensor, y: torch.Tensor, mask: torch.Tensor, loss_name: str) -> torch.Tensor:
    if loss_name == "bce":
        return F.binary_cross_entropy_with_logits(logits[mask], y[mask])

    if loss_name == "listnet":
        log_p = F.log_softmax(logits.masked_fill(~mask, -1e9), dim=-1)
        g_cnt = (y * mask.float()).sum(dim=-1, keepdim=True).clamp_min(1.0)
        target = (y * mask.float()) / g_cnt
        return -(target * log_p).sum(dim=-1).mean()

    if loss_name in ("pairwise", "pairwise_top5"):
        # All valid (gold i, distractor j) pairs within each question
        pos = (y > 0.5) & mask
        neg = (y <= 0.5) & mask
        pair_mask = pos[:, :, None] & neg[:, None, :]  # (B, N, N)
        diff = logits[:, :, None] - logits[:, None, :]  # (B, N, N)
        pair_loss = F.softplus(-diff)

        if loss_name == "pairwise_top5":
            # Upweight distractors near/above the top-5 cutoff of each question
            masked_s = logits.detach().masked_fill(~mask, -1e9)
            k_cut = min(5, logits.shape[1])
            top5_thresh = torch.topk(masked_s, k=k_cut, dim=-1).values[:, -1:]  # (B, 1)
            hard_w = 1.0 + 2.0 * torch.sigmoid(logits.detach() - top5_thresh)  # (B, N)
            pair_loss = pair_loss * hard_w[:, None, :]

        pair_loss = pair_loss * pair_mask.float()
        per_q_cnt = pair_mask.float().sum(dim=(1, 2)).clamp_min(1.0)
        per_q_loss = pair_loss.sum(dim=(1, 2)) / per_q_cnt
        valid_q = pair_mask.any(dim=(1, 2)).float()
        return (per_q_loss * valid_q).sum() / valid_q.sum().clamp_min(1.0)

    raise ValueError(f"Unknown loss: {loss_name}")


# ---------------------------------------------------------------------------
# Evaluation metrics (matches gnn_rerank & connectivity.py conventions)
# ---------------------------------------------------------------------------

@torch.no_grad()
def evaluate_scores(scores: torch.Tensor, data: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Compute all_gold@5, all_gold@G, recall@5, connectivity slices, by-hop, and tie rate."""
    mask = data["mask"].numpy()
    y = data["y"].numpy()
    hops = data["hops"].numpy()
    k3_groups = data["k3_groups"].numpy()
    s_np = scores.detach().cpu().numpy()

    n_q = mask.shape[0]
    ag5 = np.zeros(n_q, dtype=np.float64)
    agG = np.zeros(n_q, dtype=np.float64)
    rec5 = np.zeros(n_q, dtype=np.float64)
    ties = 0

    for q in range(n_q):
        m = mask[q]
        sc = s_np[q, m]
        gold = y[q, m] > 0.5
        n_gold = int(gold.sum())
        order = np.argsort(-sc, kind="stable")
        top5 = order[: min(5, len(order))]
        topG = order[: min(n_gold, len(order))]
        hits5 = int(gold[top5].sum())
        hitsG = int(gold[topG].sum())
        ag5[q] = 1.0 if hits5 == n_gold else 0.0
        agG[q] = 1.0 if hitsG == n_gold else 0.0
        rec5[q] = hits5 / max(1, n_gold)
        # Check exact ties among top-5 boundary or all passages
        if len(np.unique(np.round(sc, 6))) < len(sc):
            ties += 1

    res: dict[str, Any] = {
        "n": int(n_q),
        "all_gold@5": float(100.0 * ag5.mean()),
        "all_gold@G": float(100.0 * agG.mean()),
        "recall@5": float(100.0 * rec5.mean()),
        "tie_rate": float(100.0 * ties / max(1, n_q)),
    }
    for g_id, g_name in [(0, "all_linked"), (1, "some_linked"), (2, "none_linked")]:
        sel = k3_groups == g_id
        res[g_name] = float(100.0 * ag5[sel].mean()) if sel.any() else None
    for h in sorted(set(int(x) for x in hops)):
        sel = hops == h
        if sel.sum() >= 20:
            res[f"hop_{h}"] = float(100.0 * ag5[sel].mean())
    sel_4h_all = (hops == 4) & (k3_groups == 0)
    if sel_4h_all.any():
        res["4h_all_linked"] = float(100.0 * ag5[sel_4h_all].mean())
    return res


@torch.no_grad()
def predict_all(model: nn.Module, data: dict[str, torch.Tensor], batch_size: int = 256) -> torch.Tensor:
    model.eval()
    n_q = data["mask"].shape[0]
    preds = []
    for start in range(0, n_q, batch_size):
        end = min(start + batch_size, n_q)
        out = model(
            data["node_x"][start:end],
            data["own"][start:end],
            data["edge_e"][start:end],
            data["adj_mask"][start:end],
        )
        preds.append(out)
    return torch.cat(preds, dim=0)


# ---------------------------------------------------------------------------
# Single run trainer (worker-safe)
# ---------------------------------------------------------------------------

def make_model(cfg: dict[str, Any], in_dim: int, edge_dim: int) -> nn.Module:
    if cfg["arch"] == "linear":
        return LinearBridge(edge_dim=edge_dim)
    return BridgeGNN(
        in_dim=in_dim,
        edge_dim=edge_dim,
        hidden=cfg.get("hidden", 32),
        layers=cfg.get("layers", 3),
        agg=cfg.get("agg", "max"),
        readout=cfg.get("readout", "signed"),
        dropout=cfg.get("dropout", 0.1),
    )


def run_one_job(job: dict[str, Any]) -> dict[str, Any]:
    """Execute one (stage, dataset, config_name, seed) training + evaluation job."""
    torch.set_num_threads(job.get("threads", 2))
    stage = job["stage"]
    dataset = job["dataset"]
    name = job["name"]
    cfg = job["cfg"]
    seed = job["seed"]
    save_ckpt = job.get("save_ckpt", False)

    out_json = RUNS_DIR / stage / dataset / name / f"seed_{seed}.json"
    if out_json.exists():
        return json.loads(out_json.read_text())

    t0 = time.time()
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    # Load only the splits needed
    val_cache = torch.load(CACHE_DIR / dataset / "val.pt", map_location="cpu", weights_only=True)
    dev_cache = torch.load(CACHE_DIR / dataset / "dev.pt", map_location="cpu", weights_only=True)

    val_data = build_tensors(val_cache, cfg)
    dev_data = build_tensors(dev_cache, cfg)

    protocol = cfg.get("protocol", "train")
    if protocol == "val_half":
        fit_idx, sel_idx = grouped_val_halves(val_data["gold_groups"], seed)
        train_data = slice_batch(val_data, fit_idx)
        select_data = slice_batch(val_data, sel_idx)
    else:
        train_cache = torch.load(CACHE_DIR / dataset / "train.pt", map_location="cpu", weights_only=True)
        train_data = build_tensors(train_cache, cfg)
        select_data = val_data
        del train_cache
    del val_cache, dev_cache

    in_dim = train_data["node_x"].shape[-1]
    edge_dim = train_data["edge_e"].shape[-1]
    model = make_model(cfg, in_dim, edge_dim)
    n_params = sum(p.numel() for p in model.parameters())

    lr = cfg.get("lr", 3e-3 if cfg["arch"] != "linear" else 2e-2)
    wd = cfg.get("wd", 1e-4)
    epochs = cfg.get("epochs", 30)
    batch_size = cfg.get("batch_size", 64)
    loss_name = cfg.get("loss", "pairwise_top5")

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    # Epoch 0 baseline check (since skip is zero-init, epoch 0 is always safe fallback!)
    sel_scores_0 = predict_all(model, select_data)
    sel_m0 = evaluate_scores(sel_scores_0, select_data)
    best_key = (sel_m0["all_gold@5"], sel_m0["recall@5"], sel_m0["all_gold@G"])
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    n_train = train_data["mask"].shape[0]
    g = torch.Generator().manual_seed(seed + 1000)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, generator=g)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            logits = model(
                train_data["node_x"][idx],
                train_data["own"][idx],
                train_data["edge_e"][idx],
                train_data["adj_mask"][idx],
            )
            loss = compute_loss(logits, train_data["y"][idx], train_data["mask"][idx], loss_name)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        sel_scores = predict_all(model, select_data)
        sel_m = evaluate_scores(sel_scores, select_data)
        key = (sel_m["all_gold@5"], sel_m["recall@5"], sel_m["all_gold@G"])
        if key > best_key:
            best_key = key
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    sel_final = evaluate_scores(predict_all(model, select_data), select_data)
    dev_final = evaluate_scores(predict_all(model, dev_data), dev_data)

    if save_ckpt:
        ckpt_path = CKPT_DIR / stage / dataset / name / f"seed_{seed}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"state_dict": best_state, "cfg": cfg, "in_dim": in_dim, "edge_dim": edge_dim}, ckpt_path)

    result = {
        "stage": stage,
        "dataset": dataset,
        "name": name,
        "seed": seed,
        "cfg": cfg,
        "params": n_params,
        "best_epoch": best_epoch,
        "seconds": round(time.time() - t0, 2),
        "select": sel_final,
        "dev": dev_final,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2))
    return result


# ---------------------------------------------------------------------------
# Stage definitions (the full scientific ladder!)
# ---------------------------------------------------------------------------

def stage1_configs() -> dict[str, dict[str, Any]]:
    """MuSiQue Standalone (NO Cross-Encoder) architecture, edge, aggregation, loss, depth & sparsity ablations."""
    base = dict(
        arch="bridge", use_ce=False, use_qcos=True, use_qlex=False,
        edge_set="full", agg="max", readout="signed", layers=3, hidden=32,
        loss="pairwise_top5", sparsity="dense", protocol="train",
        epochs=30, batch_size=64, lr=3e-3,
    )
    cfgs: dict[str, dict[str, Any]] = {}
    # Question-blind topology controls (ZERO question info, pure passage-to-passage graph!)
    cfgs["s1_qblind_bge"] = {**base, "qblind": True, "use_qcos": False, "edge_set": "bge_only"}
    cfgs["s1_qblind_full"] = {**base, "qblind": True, "use_qcos": False, "edge_set": "full"}
    # Linear 1-hop control
    cfgs["s1_linear_bridge"] = {**base, "arch": "linear", "lr": 2e-2, "epochs": 25}
    # Edge channel ladder
    cfgs["s1_edge_bge_only"] = {**base, "edge_set": "bge_only"}
    cfgs["s1_edge_bge_title"] = {**base, "edge_set": "bge_title"}
    cfgs["s1_edge_bge_tfidf"] = {**base, "edge_set": "bge_tfidf"}
    cfgs["s1_edge_full"] = {**base, "edge_set": "full"}
    cfgs["s1_edge_full_qlex"] = {**base, "edge_set": "full", "use_qlex": True}
    # Aggregation ablation (both on BGE-only and full edges)
    cfgs["s1_agg_bge_attn"] = {**base, "edge_set": "bge_only", "agg": "attn"}
    cfgs["s1_agg_bge_mean"] = {**base, "edge_set": "bge_only", "agg": "mean"}
    cfgs["s1_agg_full_attn"] = {**base, "edge_set": "full", "agg": "attn"}
    cfgs["s1_agg_full_lse"] = {**base, "edge_set": "full", "agg": "lse"}
    cfgs["s1_agg_full_mean"] = {**base, "edge_set": "full", "agg": "mean"}
    cfgs["s1_agg_full_nonneg"] = {**base, "edge_set": "full", "agg": "max", "readout": "nonneg"}
    # Loss ablation
    cfgs["s1_loss_bce"] = {**base, "loss": "bce"}
    cfgs["s1_loss_listnet"] = {**base, "loss": "listnet"}
    cfgs["s1_loss_pairwise"] = {**base, "loss": "pairwise"}
    # Depth & sparsity ablation
    cfgs["s1_depth_L1"] = {**base, "layers": 1}
    cfgs["s1_depth_L2"] = {**base, "layers": 2}
    cfgs["s1_depth_L4"] = {**base, "layers": 4}
    cfgs["s1_sparse_k3"] = {**base, "sparsity": "k3"}
    cfgs["s1_sparse_k1_title"] = {**base, "sparsity": "k1_title"}
    return cfgs


def stage2_configs() -> dict[str, dict[str, Any]]:
    """MuSiQue Honest Hybrid (CE + Graph, grouped val-half fit, zero CE leakage)."""
    base = dict(
        arch="bridge", use_ce=True, use_qcos=False, use_qlex=False,
        edge_set="full", agg="max", readout="signed", layers=2, hidden=32,
        loss="pairwise_top5", sparsity="dense", protocol="val_half",
        epochs=120, batch_size=64, lr=2e-3, wd=3e-4, dropout=0.15,
    )
    cfgs: dict[str, dict[str, Any]] = {}
    cfgs["s2_linear_bridge"] = {**base, "arch": "linear", "lr": 2e-2, "epochs": 150, "wd": 1e-4}
    # Pure BGE edges on CE: max vs convex attn
    cfgs["s2_bge_max"] = {**base, "edge_set": "bge_only", "agg": "max"}
    cfgs["s2_bge_attn"] = {**base, "edge_set": "bge_only", "agg": "attn"}
    # Full directed bridge edges on CE
    cfgs["s2_full_max_L2"] = {**base, "layers": 2}
    cfgs["s2_full_max_L3"] = {**base, "layers": 3}
    cfgs["s2_full_nonneg_L2"] = {**base, "readout": "nonneg", "layers": 2}
    cfgs["s2_full_lse_L2"] = {**base, "agg": "lse", "layers": 2}
    cfgs["s2_full_attn_L2"] = {**base, "agg": "attn", "layers": 2}
    # Loss ablation on Honest Hybrid
    cfgs["s2_full_listnet_L2"] = {**base, "loss": "listnet"}
    cfgs["s2_full_bce_L2"] = {**base, "loss": "bce"}
    # Adding question-passage signals alongside CE
    cfgs["s2_full_qcos_L2"] = {**base, "use_qcos": True}
    cfgs["s2_full_qall_L2"] = {**base, "use_qcos": True, "use_qlex": True}
    cfgs["s2_full_qall_nonneg_L2"] = {**base, "use_qcos": True, "use_qlex": True, "readout": "nonneg"}
    # Leaked full-train CE control (exact same model trained on 18k leaked CE scores)
    cfgs["s2_leaked_full_max_L2"] = {**base, "protocol": "train", "epochs": 25, "lr": 2e-3}
    return cfgs


def stage3_configs() -> dict[str, dict[str, Any]]:
    """Cross-dataset generalization on HotpotQA and 2Wiki (Standalone + Honest Hybrid)."""
    s_base = dict(
        arch="bridge", use_ce=False, use_qcos=True, use_qlex=False,
        edge_set="full", agg="max", readout="signed", layers=2, hidden=32,
        loss="pairwise_top5", sparsity="dense", protocol="train",
        epochs=12, batch_size=128, lr=3e-3,
    )
    h_base = dict(
        arch="bridge", use_ce=True, use_qcos=False, use_qlex=False,
        edge_set="full", agg="max", readout="signed", layers=2, hidden=32,
        loss="pairwise_top5", sparsity="dense", protocol="val_half",
        epochs=60, batch_size=128, lr=2e-3, wd=3e-4, dropout=0.15,
    )
    return {
        "s3_qblind_full": {**s_base, "qblind": True, "use_qcos": False, "edge_set": "full"},
        "s3_standalone_bge_max": {**s_base, "edge_set": "bge_only"},
        "s3_standalone_full_max": {**s_base, "edge_set": "full"},
        "s3_standalone_full_qlex": {**s_base, "edge_set": "full", "use_qlex": True},
        "s3_hybrid_linear": {**h_base, "arch": "linear", "lr": 2e-2, "epochs": 80},
        "s3_hybrid_bge_max": {**h_base, "edge_set": "bge_only"},
        "s3_hybrid_full_max": {**h_base, "edge_set": "full"},
        "s3_hybrid_full_nonneg": {**h_base, "edge_set": "full", "readout": "nonneg"},
        "s3_hybrid_full_qall": {**h_base, "use_qcos": True, "use_qlex": True},
    }


CKPT_MODELS = {
    ("stage1", "musique", "s1_edge_bge_only"),
    ("stage1", "musique", "s1_edge_full"),
    ("stage1", "musique", "s1_edge_full_qlex"),
    ("stage1", "musique", "s1_agg_full_nonneg"),
    ("stage2", "musique", "s2_bge_max"),
    ("stage2", "musique", "s2_full_max_L2"),
    ("stage2", "musique", "s2_full_nonneg_L2"),
    ("stage2", "musique", "s2_full_qall_L2"),
    ("stage2", "musique", "s2_full_qall_nonneg_L2"),
}


def execute_jobs(jobs: list[dict[str, Any]], max_workers: int) -> None:
    pending = [
        j for j in jobs
        if not (RUNS_DIR / j["stage"] / j["dataset"] / j["name"] / f"seed_{j['seed']}.json").exists()
    ]
    print(f"[run] {len(jobs)} total jobs, {len(jobs)-len(pending)} cached, {len(pending)} to run (workers={max_workers})", flush=True)
    if not pending:
        return

    threads_per_worker = max(1, (os.cpu_count() or 8) // max(1, max_workers))
    for j in pending:
        j["threads"] = min(3, threads_per_worker)

    done = 0
    t0 = time.time()
    if max_workers <= 1:
        for j in pending:
            r = run_one_job(j)
            done += 1
            d = r["dev"]
            print(
                f"  [{done}/{len(pending)}] {r['stage']}/{r['dataset']}/{r['name']} s={r['seed']} "
                f"dev@5={d['all_gold@5']:.2f}% @G={d['all_gold@G']:.2f}% "
                f"(all={d['all_linked']:.1f} none={d['none_linked']:.1f}) ep={r['best_epoch']} ({r['seconds']:.1f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = {ex.submit(run_one_job, j): j for j in pending}
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                d = r["dev"]
                print(
                    f"  [{done}/{len(pending)}] {r['stage']}/{r['dataset']}/{r['name']} s={r['seed']} "
                    f"dev@5={d['all_gold@5']:.2f}% @G={d['all_gold@G']:.2f}% "
                    f"(all={d['all_linked']:.1f} none={d['none_linked']:.1f}) ep={r['best_epoch']} ({r['seconds']:.1f}s)",
                    flush=True,
                )
    print(f"[run] Batch finished in {time.time()-t0:.1f}s", flush=True)


# ---------------------------------------------------------------------------
# Stage 4: RQ3 Robustness / Edge-Noise stress test on saved checkpoints
# ---------------------------------------------------------------------------

@torch.no_grad()
def run_stage4_robustness(seeds: tuple[int, ...] = (682, 683, 684, 685, 686)) -> None:
    out_path = OUT / "stage4_robustness.json"
    dev_cache = torch.load(CACHE_DIR / "musique" / "dev.pt", map_location="cpu", weights_only=True)
    rates = [0.0, 0.25, 0.50, 0.75, 1.0]

    targets = [
        ("stage1", "musique", "s1_edge_bge_only"),
        ("stage1", "musique", "s1_edge_full"),
        ("stage1", "musique", "s1_agg_full_nonneg"),
        ("stage2", "musique", "s2_bge_max"),
        ("stage2", "musique", "s2_full_max_L2"),
        ("stage2", "musique", "s2_full_nonneg_L2"),
        ("stage2", "musique", "s2_full_qall_L2"),
        ("stage2", "musique", "s2_full_qall_nonneg_L2"),
    ]
    results: dict[str, Any] = {}
    for stage, dataset, name in targets:
        ckpt_dir = CKPT_DIR / stage / dataset / name
        if not ckpt_dir.exists():
            continue
        seed_res_del: dict[str, list[float]] = {str(r): [] for r in rates}
        seed_res_perm: dict[str, list[float]] = {str(r): [] for r in rates}

        for seed in seeds:
            ckpt_file = ckpt_dir / f"seed_{seed}.pt"
            if not ckpt_file.exists():
                continue
            blob = torch.load(ckpt_file, map_location="cpu", weights_only=True)
            cfg = blob["cfg"]
            data = build_tensors(dev_cache, cfg)
            model = make_model(cfg, blob["in_dim"], blob["edge_dim"])
            model.load_state_dict(blob["state_dict"])
            model.eval()

            Q, N, _, E = data["edge_e"].shape
            for rate in rates:
                # 1. Edge deletion (mask out `rate` fraction of valid edges)
                g_rng = torch.Generator().manual_seed(seed * 100 + int(rate * 100))
                keep = torch.rand((Q, N, N), generator=g_rng) >= rate
                adj_del = data["adj_mask"] & keep
                edge_del = data["edge_e"] * adj_del.unsqueeze(-1).float()
                d_del = {**data, "adj_mask": adj_del, "edge_e": edge_del}
                m_del = evaluate_scores(predict_all(model, d_del), d_del)
                seed_res_del[str(rate)].append(m_del["all_gold@5"])

                # 2. Edge feature corruption (shuffle edge vectors among `rate` fraction of valid pairs)
                if rate == 0.0:
                    seed_res_perm[str(rate)].append(m_del["all_gold@5"])
                else:
                    edge_corrupt = data["edge_e"].clone()
                    corrupt_sel = (torch.rand((Q, N, N), generator=g_rng) < rate) & data["adj_mask"]
                    # Replace selected edge vectors with randomly sampled valid edge vectors from same question
                    for q in range(Q):
                        valid_idx = data["adj_mask"][q].nonzero(as_tuple=False)
                        sel_idx = corrupt_sel[q].nonzero(as_tuple=False)
                        if len(valid_idx) > 0 and len(sel_idx) > 0:
                            pick = torch.randint(0, len(valid_idx), (len(sel_idx),), generator=g_rng)
                            src = valid_idx[pick]
                            edge_corrupt[q, sel_idx[:, 0], sel_idx[:, 1]] = data["edge_e"][q, src[:, 0], src[:, 1]]
                    d_cor = {**data, "edge_e": edge_corrupt}
                    m_cor = evaluate_scores(predict_all(model, d_cor), d_cor)
                    seed_res_perm[str(rate)].append(m_cor["all_gold@5"])

        if seed_res_del["0.0"]:
            results[f"{stage}/{name}"] = {
                "edge_deletion": {r: float(np.mean(v)) for r, v in seed_res_del.items()},
                "edge_corruption": {r: float(np.mean(v)) for r, v in seed_res_perm.items()},
                "n_seeds": len(seed_res_del["0.0"]),
            }
            print(f"[stage4] {stage}/{name}: del={results[f'{stage}/{name}']['edge_deletion']}", flush=True)

    out_path.write_text(json.dumps(results, indent=2))
    print(f"[stage4] Wrote {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Baseline calculator & Markdown report generator
# ---------------------------------------------------------------------------

def compute_baselines() -> dict[str, dict[str, dict[str, Any]]]:
    baselines: dict[str, dict[str, dict[str, Any]]] = {}
    for ds in ("musique", "hotpotqa", "2wiki"):
        dev_p = CACHE_DIR / ds / "dev.pt"
        if not dev_p.exists():
            continue
        c = torch.load(dev_p, map_location="cpu", weights_only=True)
        d = {"mask": c["mask"], "y": c["y"], "hops": c["hops"], "k3_groups": c["k3_groups"]}
        baselines[ds] = {
            "Cosine": evaluate_scores(c["q_cos"], d),
            "Cross-Encoder": evaluate_scores(c["ce"], d),
        }
    return baselines


def aggregate_group(runs: list[dict[str, Any]], ref_ag5: float | None = None) -> dict[str, Any]:
    def mean_rng(vals):
        return f"{np.mean(vals):.2f}% [{np.min(vals):.2f}, {np.max(vals):.2f}]"

    def mean_opt(key):
        vals = [r["dev"].get(key) for r in runs if r["dev"].get(key) is not None]
        return f"{np.mean(vals):.1f}%" if vals else "—"

    ag5s = [r["dev"]["all_gold@5"] for r in runs]
    agGs = [r["dev"]["all_gold@G"] for r in runs]
    sels = [r["select"]["all_gold@5"] for r in runs]
    ties = [r["dev"]["tie_rate"] for r in runs]
    eps = [r["best_epoch"] for r in runs]
    wins = sum(1 for v in ag5s if ref_ag5 is not None and v > ref_ag5)
    return {
        "n": len(runs),
        "params": runs[0]["params"],
        "mean_ag5": float(np.mean(ag5s)),
        "dev@5": mean_rng(ag5s),
        "dev@G": f"{np.mean(agGs):.2f}%",
        "sel@5": f"{np.mean(sels):.2f}%",
        "all_linked": mean_opt("all_linked"),
        "some_linked": mean_opt("some_linked"),
        "none_linked": mean_opt("none_linked"),
        "hop_2": mean_opt("hop_2"),
        "hop_3": mean_opt("hop_3"),
        "hop_4": mean_opt("hop_4"),
        "4h_all": mean_opt("4h_all_linked"),
        "ties": f"{np.mean(ties):.1f}%",
        "epochs": ",".join(str(e) for e in eps),
        "wins": f"{wins}/{len(runs)}" if ref_ag5 is not None else "—",
    }


def write_report() -> None:
    baselines = compute_baselines()
    lines = [
        "# BridgeGNN Multi-Seed Experiment Report",
        f"_Generated at {time.strftime('%Y-%m-%d %H:%M:%S')}_",
        "",
        "## Exact Baselines (Dev)",
        "",
        "| Dataset | Method | Dev `all_gold@5` | Dev `all_gold@G` | All Linked | Some Linked | None Linked | 4h All Linked |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for ds, methods in baselines.items():
        for mname, m in methods.items():
            h4 = f"{m['4h_all_linked']:.1f}%" if "4h_all_linked" in m else "—"
            al = f"{m['all_linked']:.1f}%" if m.get("all_linked") is not None else "—"
            sl = f"{m['some_linked']:.1f}%" if m.get("some_linked") is not None else "—"
            nl = f"{m['none_linked']:.1f}%" if m.get("none_linked") is not None else "—"
            lines.append(
                f"| {ds} | {mname} | **{m['all_gold@5']:.2f}%** | {m['all_gold@G']:.2f}% | {al} | {sl} | {nl} | {h4} |"
            )

    def render_stage(title: str, stage: str, dataset: str, order: list[str], ref_ag5: float | None):
        stage_dir = RUNS_DIR / stage / dataset
        if not stage_dir.exists():
            return
        lines.extend([
            "",
            f"## {title} ({dataset})",
            "",
            "| Config | Seeds | Params | Dev `all_gold@5` (mean [min, max]) | `all_gold@G` | All Lnk | None Lnk | 2h | 3h | 4h | 4h All | Wins > Base | Best Ep |",
            "|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ])
        for name in order:
            cdir = stage_dir / name
            if not cdir.exists():
                continue
            runs = [json.loads(p.read_text()) for p in sorted(cdir.glob("seed_*.json"))]
            if not runs:
                continue
            a = aggregate_group(runs, ref_ag5)
            lines.append(
                f"| `{name}` | {a['n']} | {a['params']:,} | **{a['dev@5']}** | {a['dev@G']} | "
                f"{a['all_linked']} | {a['none_linked']} | {a['hop_2']} | {a['hop_3']} | {a['hop_4']} | {a['4h_all']} | {a['wins']} | {a['epochs']} |"
            )

    mus_cos = baselines.get("musique", {}).get("Cosine", {}).get("all_gold@5")
    mus_ce = baselines.get("musique", {}).get("Cross-Encoder", {}).get("all_gold@5")
    render_stage("Stage 1: Standalone BridgeGNN Ablations (No CE)", "stage1", "musique", list(stage1_configs().keys()), mus_cos)
    render_stage("Stage 2: Honest Hybrid Ablations (Val-Half Fit, Zero CE Leakage)", "stage2", "musique", list(stage2_configs().keys()), mus_ce)

    for ds in ("hotpotqa", "2wiki"):
        ref_cos = baselines.get(ds, {}).get("Cosine", {}).get("all_gold@5")
        ref_ce = baselines.get(ds, {}).get("Cross-Encoder", {}).get("all_gold@5")
        s3 = list(stage3_configs().keys())
        render_stage(f"Stage 3A: Cross-Dataset Standalone ({ds})", "stage3", ds, [k for k in s3 if "standalone" in k or "qblind" in k], ref_cos)
        render_stage(f"Stage 3B: Cross-Dataset Honest Hybrid ({ds})", "stage3", ds, [k for k in s3 if "hybrid" in k], ref_ce)

    rob_path = OUT / "stage4_robustness.json"
    if rob_path.exists():
        rob = json.loads(rob_path.read_text())
        lines.extend([
            "",
            "## Stage 4: RQ3 Robustness & Edge Deletion (MuSiQue Dev)",
            "",
            "| Model | Test | 0% | 25% | 50% | 75% | 100% |",
            "|---|---|---:|---:|---:|---:|---:|",
        ])
        for mname, d in rob.items():
            for kind in ("edge_deletion", "edge_corruption"):
                vals = d[kind]
                lines.append(
                    f"| `{mname}` | {kind} | {vals['0.0']:.2f}% | {vals['0.25']:.2f}% | "
                    f"{vals['0.5']:.2f}% | {vals['0.75']:.2f}% | {vals['1.0']:.2f}% |"
                )

    OUT.mkdir(parents=True, exist_ok=True)
    rep_path = OUT / "REPORT.md"
    rep_path.write_text("\n".join(lines) + "\n")
    print(f"[report] Wrote {rep_path}", flush=True)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="BridgeGNN multi-seed experiment suite")
    ap.add_argument("cmd", choices=["prepare", "stage1", "stage2", "stage3", "stage4", "report", "smoke", "all"])
    ap.add_argument("--jobs", type=int, default=4, help="Parallel worker processes for training")
    ap.add_argument("--prep-workers", type=int, default=8, help="Parallel worker processes for feature caching")
    ap.add_argument("--datasets", nargs="+", default=["musique", "hotpotqa", "2wiki"])
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)

    if args.cmd == "prepare":
        for ds in args.datasets:
            prepare_dataset(ds, workers=args.prep_workers)
        write_report()
        return

    if args.cmd == "smoke":
        # Fast end-to-end verification on MuSiQue (1 seed of 1 standalone + 1 hybrid, 5 epochs)
        prepare_dataset("musique", workers=args.prep_workers)
        s1 = {**stage1_configs()["s1_edge_full"], "epochs": 5}
        s2 = {**stage2_configs()["s2_full_max_L2"], "epochs": 20}
        for stage, name, cfg in [("smoke", "s1_full_5ep", s1), ("smoke", "s2_hybrid_20ep", s2)]:
            # Remove old smoke file if any
            p = RUNS_DIR / stage / "musique" / name / "seed_682.json"
            if p.exists():
                p.unlink()
            r = run_one_job({"stage": stage, "dataset": "musique", "name": name, "cfg": cfg, "seed": 682, "threads": 4})
            print(f"[smoke] {name}: dev@5={r['dev']['all_gold@5']:.2f}%, @G={r['dev']['all_gold@G']:.2f}%, "
                  f"all={r['dev']['all_linked']:.1f}%, none={r['dev']['none_linked']:.1f}%, "
                  f"params={r['params']}, time={r['seconds']:.1f}s", flush=True)
        return

    if args.cmd in ("stage1", "all"):
        prepare_dataset("musique", workers=args.prep_workers)
        seeds = (682, 683, 684, 685, 686)
        jobs = [
            {
                "stage": "stage1", "dataset": "musique", "name": name, "cfg": cfg, "seed": s,
                "save_ckpt": ("stage1", "musique", name) in CKPT_MODELS,
            }
            for name, cfg in stage1_configs().items()
            for s in seeds
        ]
        execute_jobs(jobs, args.jobs)
        write_report()

    if args.cmd in ("stage2", "all"):
        prepare_dataset("musique", workers=args.prep_workers)
        seeds = (682, 683, 684, 685, 686)
        jobs = [
            {
                "stage": "stage2", "dataset": "musique", "name": name, "cfg": cfg, "seed": s,
                "save_ckpt": ("stage2", "musique", name) in CKPT_MODELS,
            }
            for name, cfg in stage2_configs().items()
            for s in seeds
        ]
        execute_jobs(jobs, args.jobs)
        write_report()

    if args.cmd in ("stage3", "all"):
        for ds in ("hotpotqa", "2wiki"):
            prepare_dataset(ds, workers=args.prep_workers)
        seeds = (682, 683, 684)
        jobs = [
            {
                "stage": "stage3", "dataset": ds, "name": name, "cfg": cfg, "seed": s,
                "save_ckpt": False,
            }
            for ds in ("hotpotqa", "2wiki")
            for name, cfg in stage3_configs().items()
            for s in seeds
        ]
        execute_jobs(jobs, args.jobs)
        write_report()

    if args.cmd in ("stage4", "all"):
        run_stage4_robustness()
        write_report()

    if args.cmd == "report":
        write_report()


if __name__ == "__main__":
    main()

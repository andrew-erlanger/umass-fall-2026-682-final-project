"""Run every reranker on one dataset, end to end, outside Colab.

    uv run python -u scripts/run_full.py musique --out runs/musique-full-v1
    uv run python -u scripts/run_full.py musique --out runs/smoke --limit 40   # quick check
    uv run python -u scripts/run_full.py musique --out runs/musique-full-v2 --reuse-embeddings runs/musique-full-v1

Stages: prepare data, embed, baselines, cross-encoder (untuned, then fine-tuned),
cross-encoder scores for the hybrid, GNN, GNN with no edges, hybrid, results.
Each stage skips itself when its outputs already exist, so rerunning the same
command after an interruption continues from the last finished stage. A stage
that was interrupted midway (cross-encoder or GNN training) starts again from
its beginning; the partial folder is kept next to it as ``<name>.interrupted-N``.

Everything is written under ``--out``:

    prepared/      cleaned data and report.json
    embeddings/    BGE vectors per split
    checkpoints/   cross_encoder/, gnn/, gnn_k0/, hybrid/
    features/      cross-encoder scores for train, val and dev
    results/       <method>_dev.jsonl, metrics.json, results.md, by_hops.md, val_vs_dev.md

``--reuse-embeddings OLD_RUN`` copies vectors from an earlier run's folder when
only the train/val split changed. Every question is checked against a
fingerprint of its text and passage order; any mismatch and that split is
embedded from scratch.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from datasets import disable_caching

from gnn_rerank import cross_encoder as ce
from gnn_rerank import embed, gnn, graph, hybrid, hybrid_scores, preprocess, rerank, train_gnn, train_hybrid
from gnn_rerank import eval as ev

METRICS = ("recall@5", "recall@10", "all_gold@5", "all_gold@G", "mrr")
T0 = time.time()


def log(*parts) -> None:
    print(f"[{(time.time() - T0) / 60:6.1f} min]", *parts, flush=True)


def fresh_run_dir(path: Path) -> Path:
    """Training refuses a non-empty unfinished folder; set such a folder aside."""
    if path.exists() and any(path.iterdir()) and not (path / "complete.json").exists():
        n = 1
        while path.with_name(f"{path.name}.interrupted-{n}").exists():
            n += 1
        path.rename(path.with_name(f"{path.name}.interrupted-{n}"))
        log(f"set aside an interrupted run: {path.name}.interrupted-{n}")
    return path


def reuse_embeddings(ds, out: Path, source: Path, model: str = embed.DEFAULT_MODEL) -> None:
    """Assemble each split's embedding cache from another run's vectors, where the inputs are identical."""
    pool: dict[str, tuple] = {}
    for path in sorted((source / "embeddings" / "gnn").glob("*.pt")):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if saved["model"] != model or not saved.get("row_hashes") or saved.get("doc_ids") is None:
            continue
        for i, qid in enumerate(saved["question_ids"]):
            a, b = int(saved["offsets"][i]), int(saved["offsets"][i + 1])
            pool[qid] = (saved["row_hashes"][i], saved["questions"][i], saved["passages"][a:b], saved["doc_ids"][a:b])
    for split, rows in ds.items():
        target = out / "embeddings" / "gnn" / f"{split}.pt"
        if target.exists():
            continue
        hashes = [graph.row_hash(row) for row in rows]
        ids = list(rows["question_id"])
        if any(qid not in pool or pool[qid][0] != h for qid, h in zip(ids, hashes)):
            log(f"embeddings for {split}: not all found in {source}, will embed")
            continue
        parts = [pool[qid] for qid in ids]
        sizes = torch.tensor([0] + [len(p[2]) for p in parts])
        graph.GraphEmbeddings(
            model=model, question_ids=ids, questions=torch.stack([p[1] for p in parts]),
            passages=torch.cat([p[2] for p in parts]), offsets=torch.cumsum(sizes, 0),
            doc_ids=[d for p in parts for d in p[3]], row_hashes=hashes,
        ).save(target)
        log(f"embeddings for {split}: reused from {source}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", choices=("musique", "hotpotqa", "2wiki"))
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--limit", type=int, default=None, help="first N questions per split, for a quick check")
    ap.add_argument("--device", default=None, help="cuda, mps or cpu (default: best available)")
    ap.add_argument("--ce-epochs", type=int, default=1)
    ap.add_argument("--gnn-epochs", type=int, default=30)
    ap.add_argument("--neighbors", type=int, default=3)
    ap.add_argument("--reuse-embeddings", type=Path, default=None, metavar="OLD_RUN",
                    help="another run's folder to copy matching embeddings from")
    args = ap.parse_args()

    device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    out = args.out
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "run.json").write_text(json.dumps({**vars(args), "out": str(out), "device": device}, indent=2, default=str))
    disable_caching()  # a stale Hugging Face map cache can return rows from older loader code
    log(f"{args.dataset} on {device}, output in {out}")

    # 1. data
    ds, report = preprocess.prepare(args.dataset, limit=args.limit, cache_dir=out / "prepared")
    log("data:", {split: len(rows) for split, rows in ds.items()})
    log("val split:", report["val_split"], "| gold passages also gold in train:", report["gold_passages_also_gold_in_train"])

    # 2. embeddings (one verified cache per split, shared by cosine, GNN and hybrid)
    if args.reuse_embeddings is not None:
        reuse_embeddings(ds, out, args.reuse_embeddings)
    emb = {
        split: graph.cached_embeddings(ds[split], out / "embeddings" / f"{split}.pt", device=device, batch_size=64)
        for split in ("train", "val", "dev")
    }
    log("embeddings ready")

    scores: dict[str, list[list[float]]] = {}

    def dev_scores(name: str, make_reranker) -> None:
        """Score dev once and keep the file; later runs read it back."""
        path = out / "results" / f"{name}_dev.jsonl"
        if not path.exists():
            ev.evaluate(make_reranker(), ds["dev"], scores_path=path)
        scores[name] = ev.aligned(ds["dev"], ev.load_scores(path))
        log(f"dev scored: {name}")

    # 3. baselines
    dev_scores("random", lambda: rerank.RandomReranker())
    dev_scores("cosine", lambda: rerank.CosineReranker(emb["dev"]))
    dev_scores("cross_encoder_pretrained", lambda: ce.CrossEncoderReranker(device=device, batch_size=64, name="cross_encoder_pretrained"))

    # 4. cross-encoder: fine-tune, then score every split with the frozen best checkpoint
    ce_dir = fresh_run_dir(out / "checkpoints" / "cross_encoder")
    if not (ce_dir / "complete.json").exists():
        ce.train(ds["train"], ds["val"], ce_dir, config=ce.TrainConfig(epochs=args.ce_epochs, log_every=200), device=device)
    log("cross-encoder trained:", (ce_dir / "complete.json").read_text())
    source = hybrid_scores.checkpoint_hash(ce_dir / "best")
    feat = {
        split: hybrid_scores.cached_scores(
            ds[split], ce_dir / "best", out / "features" / f"{split}.jsonl", source=source, batch_size=64, device=device
        )
        for split in ("train", "val", "dev")
    }
    path = out / "results" / "cross_encoder_dev.jsonl"
    if not path.exists():
        ev.save_scores(path, ds["dev"], [feat["dev"].get(row) for row in ds["dev"]], "cross_encoder")
    scores["cross_encoder"] = ev.aligned(ds["dev"], ev.load_scores(path))
    log("cross-encoder scores exported for train, val and dev")

    # 5. GNN with edges, and with none (how much does message passing add?)
    config = train_gnn.TrainConfig(epochs=args.gnn_epochs, log_every=10_000)
    for name, k in (("gnn", args.neighbors), ("gnn_k0", 0)):
        run = fresh_run_dir(out / "checkpoints" / name)
        train_gnn.train(ds["train"], ds["val"], emb["train"], emb["val"], run,
                        graph_config=graph.GraphConfig(neighbors=k), config=config, device="cpu")
        dev_scores(name, lambda run=run, name=name: gnn.GNNReranker.load(run / "best.pt", emb["dev"], device="cpu", name=name))

    # 6. hybrid: the same GNN with the frozen cross-encoder score as one more node feature
    run = fresh_run_dir(out / "checkpoints" / "hybrid")
    train_hybrid.train(ds["train"], ds["val"], emb["train"], emb["val"], feat["train"], feat["val"], run,
                       graph_config=graph.GraphConfig(neighbors=args.neighbors), config=config, device="cpu")
    dev_scores("hybrid", lambda: hybrid.HybridReranker.load(run / "best.pt", emb["dev"], feat["dev"], device="cpu"))

    # 7. results
    metrics = {name: ev.evaluate_scores(ds["dev"], s) for name, s in scores.items()}
    (out / "results" / "metrics.json").write_text(json.dumps(metrics, indent=2))
    table = ev.results_table({(name, args.dataset): m for name, m in metrics.items()}, metrics=METRICS)
    (out / "results" / "results.md").write_text(table + "\n")
    by_hops = {
        (name, f"{args.dataset}, {hops} hops"): m
        for name, s in scores.items()
        for hops, m in ev.evaluate_by(ds["dev"], s, key="hops").items()
    }
    (out / "results" / "by_hops.md").write_text(ev.results_table(by_hops, metrics=METRICS) + "\n")
    # Validation next to dev. Settings are chosen on val, so the two should move together;
    # a model far better on val than on dev is fitting something val shares with train.
    val = {"cosine": ev.evaluate(rerank.CosineReranker(emb["val"]), ds["val"])["all_gold@5"]}
    for name in ("cross_encoder", "gnn", "gnn_k0", "hybrid"):
        val[name] = json.loads((out / "checkpoints" / name / "complete.json").read_text())["best_all_gold@5"]
    lines = ["| Method | val all_gold@5 | dev all_gold@5 |", "| --- | --- | --- |"]
    lines += [f"| {name} | {v:.3f} | {metrics[name]['all_gold@5']:.3f} |" for name, v in val.items()]
    (out / "results" / "val_vs_dev.md").write_text("\n".join(lines) + "\n")
    print(table, "\n".join(lines), sep="\n\n", flush=True)
    log("done")


if __name__ == "__main__":
    main()

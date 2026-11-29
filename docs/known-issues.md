# Known issues

Found while reviewing and running PR #2 (cross-encoder, GNN, hybrid) on 28 Nov 2026. None blocked the merge.
Evidence comes from a small local run: 1,350 MuSiQue training questions, 300 dev questions.
Full-data numbers are in [results/musique.md](results/musique.md).

## Affects results

| # | Issue | Where | Evidence | Fix |
|---|---|---|---|---|
| 1 | **Hybrid trains on leaked scores.** The cross-encoder scores the same questions it was trained on, so its scores are better in training than on dev. | `hybrid_scores.cached_scores`, `hybrid.ipynb` | Small run: hybrid all_gold@5 51.0%, cross-encoder alone 61.7% | Score train out-of-fold: train a second cross-encoder on the other half |
| 2 | **Tied GNN scores.** Passages with the same set of neighbours get exactly the same score. `GATConv` attention depends only on the sending node, so a node's own features do not set it apart. | `gnn.PassageGAT` | 6 of 6 same-neighbourhood pairs tied in 7 dev questions. Small run: GNN 31.3%, cosine 36.3%, GNN with no edges 34.3% | Skip connection, or `GATv2Conv`, or pass edge weights |
| 3 | **Edges carry no weight.** Passage-to-passage cosine picks the edges and is then discarded. | `graph.build_graph` | By reading the code | Pass cosine as `edge_attr` |
| 4 | **The GNN's raw passage vectors add nothing that carries over.** Each node gets its 768-number vector, and MuSiQue reuses each gold passage about 3.3 times in train, so the network can learn which passages tend to be gold. The question enters only through one cosine. | `gnn.PassageGAT` inputs | Full MuSiQue run: GNN with no edges 39.3% on dev, cosine 39.5%. Its val score peaks at epoch 3 and falls for 27 more epochs while training loss keeps dropping | Compare with a GNN that gets only cosines |
| 10 | **A passage's own signal is averaged away.** Its features reach its score only through the same average as its neighbours', and four in five edges from a gold passage go to a distractor. | `gnn.PassageGAT` | Full MuSiQue run, questions with no linked gold passages: GNN 16.0%, GNN with no edges 39.6%. With all gold linked: 52.1% and 48.7% | Skip connection, plus issue 3 |

## Affects running

| # | Issue | Where | Fix |
|---|---|---|---|
| 5 | **No resume for cross-encoder training.** An interrupted run cannot continue, and a non-empty run folder is refused. Full 2Wiki is about 1.5M pairs per epoch. | `cross_encoder.train` | Save optimizer state per N steps, or run outside Colab |
| 6 | **Crash window.** `experiment.json` is written after training; if the session dies in between, the next run fails on the missing file. | `notebooks/cross_encoder.ipynb` | Write the manifest before training |
| 8 | **Duplicate embedding cache.** The GNN writes its own verified copy under `gnn/`. The shared cache now has the same check (this branch), so the copy is redundant. | `graph.cached_embeddings` | Read the shared cache directly |
| 9 | **Stale local dataset cache.** `datasets.map` can reuse a cached result from older loader code and return rows without `question_type`. Local runs only; fresh Colab VMs are unaffected. | `data._finish` | `datasets.disable_caching()` or clear the HF cache |

## Fixed on this branch

| Issue | Fix |
|---|---|
| `cross_encoder.ipynb` pointed at `justin/dev`, which has no `cross_encoder.py`; the other two pointed at a deleted branch | All notebooks point at `master` |
| Notebooks showed as modified on every checkout, because nbstripout rewrites their cell ids | Stored in nbstripout's canonical form |
| **MuSiQue val leaked from train.** Val was a random 10% of train; 82% of its gold passages were also gold for a training question (dev: 0%). Epoch selection rewarded memorising passages. Dev numbers were unaffected. Found on the first full run. | `data.split_train_val` holds out whole groups of questions that share a gold passage, for MuSiQue only; `report.json` records the overlap; `preprocess.VERSION` is 4 |

## Checked and fine

| Check | Result |
|---|---|
| Tests on PR #2 | 33/33 pass |
| Tests with this branch rebased on PR #2 | 39/39 pass |
| Gold labels in scoring or edge selection | Not used |
| Dev split in model selection | Not used; all three models select on validation |
| End-to-end run on a laptop (M4 Pro, MPS) | Works; 13.5 minutes for the small run |

# HotpotQA results

Run `hotpotqa-full-v1`, 29 Nov 2026. 81,166 train / 9,019 val / 7,384 dev questions, up to 10 passages
each (all 2-hop: 5,910 bridge and 1,474 comparison on dev). One seed. Dev is the official validation
set; every model was selected on val. Recreate with `scripts/run_full.py hotpotqa` (5.1 hours on an M4 Pro).

## Dev, all questions

| Reranker | all_gold@5 | recall@5 | recall@10 | all_gold@G | MRR |
|---|---|---|---|---|---|
| Random | 22.3% | 50.1% | 100.0% | 2.0% | 0.429 |
| Cosine (BGE-base) | 85.4% | 92.5% | 100.0% | 56.0% | 0.949 |
| Cross-encoder, as downloaded | 73.9% | 86.7% | 100.0% | 45.7% | 0.953 |
| **Cross-encoder, fine-tuned** | 98.6% | 99.3% | 100.0% | 87.4% | 0.989 |
| GNN, no edges | 91.3% | 95.5% | 100.0% | 63.7% | 0.950 |
| GNN | 74.5% | 86.2% | 100.0% | 23.9% | 0.793 |
| Hybrid | 90.6% | 95.2% | 100.0% | 36.0% | 0.882 |

`recall@10` is 100% because HotpotQA has at most 10 candidate passages per question. `all_gold@G`
requires the top 2 passages to be the exact 2 gold passages.

## Val against dev, all_gold@5

| Reranker | Val | Dev | Epoch kept |
|---|---|---|---|
| Cosine (BGE-base) | 88.0% | 85.4% | not trained |
| Cross-encoder, fine-tuned | 98.7% | 98.6% | 1 of 1 |
| GNN, no edges | 93.9% | 91.3% | 6 of 30 |
| GNN | 74.9% | 74.5% | 16 of 30 |
| Hybrid | 90.7% | 90.6% | 1 of 30 |

Val uses a random 10% split of train: 58.9% of val gold passages are also gold in train, matching
dev's 59.1%. Val and dev track closely across every method.

## RQ2: are the gold passages linked in the graph?

kNN graph with k=3. *All linked*: the two gold passages share an edge. *None linked*: no edge between
them. Edges: 4.3% gold-gold, 36.2% gold-distractor, 59.5% distractor-distractor.

`all_gold@5` on dev. Recreate with `scripts/connectivity.py <run folder>`.

| Questions | Gold passages | n | Cosine | Cross-encoder | GNN, no edges | GNN | Hybrid |
|---|---|---|---|---|---|---|---|
| all (2 hops) | all linked | 6,592 | 85.5% | 98.7% | 91.5% | 79.2% | 93.2% |
| all (2 hops) | none linked | 792 | 83.8% | 97.6% | 89.9% | 35.1% | 68.8% |

## What stands out

| Observation | Numbers |
|---|---|
| The fine-tuned cross-encoder is near ceiling after one epoch. | 98.6% all_gold@5, 87.4% all_gold@G |
| GNN with no edges beats cosine, unlike MuSiQue, because 59% of dev gold passages also appear as gold in train. | 91.3% vs 85.4% (MuSiQue: 39.3% vs 39.5%) |
| Adding k=3 edges hurts badly everywhere, even when both gold passages are linked (heavy averaging on a 10-node graph). | all linked: 79.2% vs 91.5%; none linked: 35.1% vs 89.9% |
| The hybrid drops below the cross-encoder it is given, and collapses on unlinked questions and top-2 precision. | 90.6% vs 98.6% overall; 36.0% vs 87.4% all_gold@G; 68.8% vs 97.6% none linked |

The hybrid row is affected by the known in-sample cross-encoder training leak; causes and fixes are
in [known issues](../known-issues.md).

# 2WikiMultiHopQA results

Run `2wiki-full-v1`, 29 Nov 2026. 150,708 train / 16,746 val / 12,576 dev questions, up to 10 passages
each (9,825 two-hop and 2,751 four-hop on dev). One seed. Dev is the official validation set; every
model was selected on val. Recreate with `scripts/run_full.py 2wiki` (8.5 hours on an M4 Pro).

## Dev, all questions

| Reranker | all_gold@5 | recall@5 | recall@10 | all_gold@G | MRR |
|---|---|---|---|---|---|
| Random | 18.4% | 50.5% | 100.0% | 1.9% | 0.475 |
| Cosine (BGE-base) | 69.9% | 87.6% | 100.0% | 43.3% | 0.989 |
| Cross-encoder, as downloaded | 61.5% | 82.9% | 100.0% | 37.0% | 0.981 |
| **Cross-encoder, fine-tuned** | 99.5% | 99.8% | 100.0% | 95.8% | 1.000 |
| GNN, no edges | 96.9% | 98.5% | 100.0% | 82.5% | 0.982 |
| GNN | 82.3% | 92.2% | 100.0% | 44.3% | 0.873 |
| Hybrid | 97.6% | 98.8% | 100.0% | 90.3% | 0.991 |

`recall@10` is 100% because 2WikiMultiHopQA has at most 10 candidate passages per question. `all_gold@G`
requires the top G passages (2 or 4) to be the exact gold passages.

## Dev, all_gold@5 by number of hops

| Reranker | 2 hops (9,825) | 4 hops (2,751) |
|---|---|---|
| Random | 22.9% | 2.2% |
| Cosine (BGE-base) | 82.2% | 26.0% |
| Cross-encoder, as downloaded | 75.7% | 10.8% |
| **Cross-encoder, fine-tuned** | 99.4% | 100.0% |
| GNN, no edges | 96.6% | 98.1% |
| GNN | 85.8% | 70.2% |
| Hybrid | 97.2% | 98.9% |

## Val against dev, all_gold@5

| Reranker | Val | Dev | Epoch kept |
|---|---|---|---|
| Cosine (BGE-base) | 76.2% | 69.9% | not trained |
| Cross-encoder, fine-tuned | 99.9% | 99.5% | 1 of 1 |
| GNN, no edges | 99.0% | 96.9% | 22 of 30 |
| GNN | 86.0% | 82.3% | 27 of 30 |
| Hybrid | 99.6% | 97.6% | 9 of 30 |

Val uses a random 10% split of train: 66.0% of val gold passages are also gold in train, matching
dev's 68.1%. Val and dev track closely across every method.

## RQ2: are the gold passages linked in the graph?

kNN graph with k=3. *All linked*: the gold passages form one connected piece through gold-to-gold edges.
*Some linked*: at least one gold-to-gold edge. *None linked*: no gold-to-gold edge.
Edges: 7.9% gold-gold, 34.5% gold-distractor, 57.7% distractor-distractor.

`all_gold@5` on dev. Recreate with `scripts/connectivity.py <run folder>`.

| Questions | Gold passages | n | Cosine | Cross-encoder | GNN, no edges | GNN | Hybrid |
|---|---|---|---|---|---|---|---|
| all | all linked | 10,910 | 67.5% | 99.5% | 96.9% | 85.0% | 97.3% |
| all | some linked | 162 | 9.3% | 100.0% | 93.8% | 41.4% | 99.4% |
| all | none linked | 1,504 | 94.4% | 99.8% | 97.4% | 67.8% | 99.6% |
| 2 hops | all linked | 8,321 | 80.1% | 99.4% | 96.4% | 89.0% | 96.7% |
| 2 hops | none linked | 1,504 | 94.4% | 99.8% | 97.4% | 67.8% | 99.6% |
| 4 hops | all linked | 2,589 | 27.0% | 100.0% | 98.4% | 72.0% | 98.9% |
| 4 hops | some linked | 162 | 9.3% | 100.0% | 93.8% | 41.4% | 99.4% |

## What stands out

| Observation | Numbers |
|---|---|
| The fine-tuned cross-encoder reaches ceiling, including 100.0% on 4-hop questions. | 99.5% all_gold@5, 95.8% all_gold@G |
| GNN with no edges jumps far above cosine (68% of dev gold passages are also gold in train, plus template-structured 4-hop passages). | 96.9% vs 69.9%; 4 hops: 98.1% vs 26.0% |
| Adding k=3 edges still hurts GNN in every connectivity group, and drops hardest when gold passages are only partly or not linked. | all linked: 85.0% vs 96.9%; some linked: 41.4% vs 93.8%; none linked: 67.8% vs 97.4% |
| The hybrid remains slightly below the cross-encoder it is given, especially on exact top-G ranking. | 97.6% vs 99.5% all_gold@5; 90.3% vs 95.8% all_gold@G |

The hybrid row is affected by the known in-sample cross-encoder training leak; causes and fixes are
in [known issues](../known-issues.md).

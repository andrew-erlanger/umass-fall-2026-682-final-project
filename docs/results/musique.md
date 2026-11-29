# MuSiQue results

Run `musique-full-v2`, 28 Nov 2026. 18,012 train / 1,926 val / 2,417 dev questions, 20 passages each.
One seed. Dev is the official dev set; every model was selected on val. Recreate with
`scripts/run_full.py musique` (about 2 hours on an M4 Pro; 78 minutes with embeddings reused).

## Dev, all questions

| Reranker | all_gold@5 | recall@5 | recall@10 | all_gold@G | MRR |
|---|---|---|---|---|---|
| Random | 2.5% | 25.0% | 50.5% | 0.1% | 0.324 |
| Cosine (BGE-base) | 39.5% | 70.4% | 86.2% | 17.1% | 0.876 |
| Cross-encoder, as downloaded | 30.5% | 64.9% | 77.9% | 14.2% | 0.873 |
| **Cross-encoder, fine-tuned** | 66.2% | 85.2% | 95.5% | 37.4% | 0.945 |
| GNN, no edges | 39.3% | 70.0% | 87.5% | 15.7% | 0.839 |
| GNN | 36.5% | 65.8% | 86.4% | 11.3% | 0.736 |
| Hybrid | 47.7% | 75.7% | 89.4% | 25.7% | 0.923 |

all_gold@5: every gold passage is in the top 5. all_gold@G: every gold passage is in the top G, where G is the number of gold passages.

## Dev, all_gold@5 by number of hops

| Reranker | 2 hops (1,252) | 3 hops (760) | 4 hops (405) |
|---|---|---|---|
| Random | 4.2% | 1.1% | 0.0% |
| Cosine (BGE-base) | 56.2% | 29.6% | 6.4% |
| Cross-encoder, as downloaded | 44.5% | 21.4% | 4.2% |
| **Cross-encoder, fine-tuned** | 77.5% | 65.1% | 33.3% |
| GNN, no edges | 55.2% | 28.4% | 10.9% |
| GNN | 48.4% | 28.4% | 15.1% |
| Hybrid | 60.1% | 43.0% | 17.8% |

Dev is 52% / 31% / 17% two-, three- and four-hop; train is 72% / 22% / 6%.

## Val against dev, all_gold@5

| Reranker | Val | Dev | Epoch kept |
|---|---|---|---|
| Cosine (BGE-base) | 52.2% | 39.5% | not trained |
| Cross-encoder, fine-tuned | 80.6% | 66.2% | 1 of 1 |
| GNN, no edges | 53.4% | 39.3% | 3 of 30 |
| GNN | 45.8% | 36.5% | 12 of 30 |
| Hybrid | 62.0% | 47.7% | 3 of 30 |

Val is easier than dev for every method, by a similar ratio, and ranks the methods the same way.

## RQ2: are the gold passages linked in the graph?

kNN graph with k=3. *All linked*: the gold passages form one connected piece through gold-to-gold edges.
*Some linked*: at least one gold-to-gold edge. *None linked*: no gold-to-gold edge.
Edges: 3.1% gold-gold, 22.6% gold-distractor, 74.3% distractor-distractor.

all_gold@5 on dev. Recreate with `scripts/connectivity.py <run folder>`.

| Questions | Gold passages | n | Cosine | Cross-encoder | GNN, no edges | GNN | Hybrid |
|---|---|---|---|---|---|---|---|
| all | all linked | 1460 | 48.6% | 74.9% | 48.7% | 52.1% | 56.4% |
| all | some linked | 550 | 15.6% | 44.2% | 14.4% | 10.4% | 27.6% |
| all | none linked | 407 | 38.8% | 64.6% | 39.6% | 16.0% | 43.5% |
| 2 hops | all linked | 941 | 59.1% | 80.3% | 58.1% | 58.3% | 64.3% |
| 2 hops | none linked | 311 | 47.3% | 68.8% | 46.3% | 18.3% | 47.6% |
| 3 hops | all linked | 342 | 37.7% | 70.5% | 38.0% | 44.7% | 48.5% |
| 3 hops | some linked | 323 | 26.3% | 63.5% | 21.4% | 17.0% | 40.9% |
| 3 hops | none linked | 95 | 11.6% | 51.6% | 17.9% | 8.4% | 30.5% |
| 4 hops | all linked | 177 | 14.1% | 54.8% | 19.2% | 33.3% | 29.4% |
| 4 hops | some linked | 227 | 0.4% | 16.7% | 4.4% | 0.9% | 8.8% |
| 4 hops | none linked | 1 | 0.0% | 0.0% | 0.0% | 0.0% | 0.0% |

## What stands out

| Observation | Numbers |
|---|---|
| The fine-tuned cross-encoder is far ahead. | 66.2%, next best 47.7% |
| The GNN with no edges matches cosine: the raw vectors add nothing that carries over to new passages. | 39.3% and 39.5% |
| Edges help when the gold passages are linked, more on longer chains. | all linked: 52.1% with edges, 48.7% without; 4 hops: 33.3%, 19.2% |
| Edges hurt badly when no gold passages are linked. | none linked: 16.0% with edges, 39.6% without |
| The hybrid is worse than the cross-encoder score it is given. | 47.7% and 66.2% on dev; 62.0% and 80.6% on val |

Causes and fixes are in [known issues](../known-issues.md).

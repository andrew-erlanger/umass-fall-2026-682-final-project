# Ideas

Two ideas from Andrew, 28 Nov 2026. Each has the context it came out of, the idea, and what result
would settle it. Both were tried on MuSiQue on 29 Nov: see [Results](#results-29-nov-2026).

Numbers in the two idea sections are all_gold@5 on MuSiQue dev from the project run `musique-full-v2`, one seed
([results](docs/results/musique.md), [known issues](docs/known-issues.md)).

| # | Idea | Fixes | Status |
|---|---|---|---|
| 1 | [Geometry GNN](#1-geometry-gnn-cosines-only-no-raw-vectors): give the GNN cosines only, no raw vectors | the GNN memorising passages | tried: raw vectors not needed |
| 2 | [Skip connection](#2-skip-connection-own-score--correction-from-the-graph): score = the passage's own score + a correction from the graph | neighbours drowning out a passage's own evidence; the hybrid losing to its own input | tried: fixes the collapse, does not beat the cross-encoder |

## Results, 29 Nov 2026

MuSiQue only. 14 variants, 3 seeds each, the project's training recipe, epoch chosen on val.
Dev all_gold@5: mean of the seeds, lowest and highest in brackets. **Not project results.**
Code: `experiments/ladder.py`. Outputs: `ideas-runs/musique/` in this worktree (git-ignored); full table in `summary.md` there.

Inputs: *raw* = the 768 numbers + question cosine (today). *cos* = question cosine only.
*cos4* = question cosine plus three versions of it measured against the question's other passages.
*Edge cosine* = passage-to-passage cosine given on each edge. *Skip* = idea 2. The skipped score is the question cosine
(rescaled within the question, same ranking) or, for the hybrid, the cross-encoder score.

| Model | Inputs | Edge cosine | Skip | Weights | Dev | All linked | None linked | 4 hops, all linked | Epoch kept |
|---|---|---|---|---|---|---|---|---|---|
| Cosine, not trained | | | | 0 | 39.5% | 48.6% | 38.8% | 14.1% | |
| GNN, no edges (today) | raw | | | 197,891 | 39.1% [38.5, 40.1] | 49.2% | 37.1% | 17.5% | 2, 5, 2 |
| GNN (today) | raw | | | 197,891 | 37.6% [36.8, 38.4] | 53.9% | 18.3% | 33.5% | 11, 7, 8 |
| + skip | raw | | yes | 197,894 | 43.3% [42.0, 44.4] | 55.3% | 36.9% | 24.1% | 5, 6, 8 |
| + skip + edge cosine | raw | yes | yes | 198,408 | 43.6% [42.5, 44.9] | 56.2% | 36.5% | 23.7% | 9, 11, 5 |
| + edge cosine | raw | yes | | 198,405 | 44.8% [38.2, 48.6] | 60.7% | 28.3% | 30.9% | 6, 5, 4 |
| Cosine only | cos | | | 1,283 | 38.6% [37.7, 39.6] | 55.3% | 19.4% | 29.6% | 30, 30, 30 |
| **Cosine only + edge cosine** | cos | yes | | 1,797 | **48.6% [48.2, 48.9]** | 65.7% | 31.7% | 28.4% | 8, 19, 7 |
| Cosine only + edge cosine + skip | cos | yes | yes | 1,800 | 44.4% [43.7, 45.0] | 57.1% | 36.1% | 20.0% | 23, 26, 26 |
| cos4 + edge cosine | cos4 | yes | | 2,565 | 40.4% [33.6, 48.9] | 54.8% | 28.4% | 28.4% | 1, 22, 26 |
| **cos4 + edge cosine + skip** | cos4 | yes | yes | 2,568 | **48.7% [48.4, 49.2]** | 64.4% | 35.0% | 24.1% | 30, 28, 17 |
| Cross-encoder, given | | | | | 66.2% | 74.9% | 64.6% | 54.8% | |
| Hybrid (today) | raw + CE | | | 198,147 | 48.0% [47.0, 48.7] | 59.3% | 39.8% | 37.1% | 3, 1, 1 |
| Hybrid + skip | raw + CE | | yes | 198,150 | 65.2% [64.7, 65.5] | 73.2% | 64.9% | 47.8% | 3, 4, 3 |
| Hybrid, cos4 + edge cosine + skip | cos4 + CE | yes | yes | 2,824 | 66.4% [65.3, 67.0] | 75.4% | 63.3% | 49.2% | 19, 3, 3 |

Today's three models, retrained here, land where the project run did (37.6 / 39.1 / 48.0 against 36.5 / 39.3 / 47.7).

### What it says

| Finding | Numbers |
|---|---|
| **The passage-to-passage cosine on the edges is the biggest gain.** We compute it and throw it away. | cosine only: 38.6% without it, 48.6% with it. All linked: 55.3% to 65.7% |
| **The raw vectors are not needed (idea 1).** A model 150 times smaller matches today's GNN. | 1,283 weights: 38.6%. 197,891 weights: 37.6% |
| **The raw vectors are what gets memorised.** Without them training loss stops falling and val does not peak early. | Train loss at epoch 30: 0.32 without, 0.20 with. Epoch kept: 30, 30, 30 against 11, 7, 8 |
| **With edge cosines, the raw vectors make training unreliable.** | raw: 38.2% to 48.6% across seeds. cosine only: 48.2% to 48.9% |
| **The skip connection fixes the collapse (idea 2).** | GNN, none linked: 18.3% to 36.9%. Overall 37.6% to 43.3%, now above cosine |
| **The skip connection fixes the hybrid, up to the cross-encoder and no further.** | 48.0% to 65.2%, and 66.4% with cosine-only inputs. Cross-encoder alone: 66.2% |
| **A cosine-only GNN matches today's hybrid without any cross-encoder.** | 48.6% and 48.0% |
| Tied scores go away with either the skip or the edge cosine. | 34% of questions to 0% |

### What did not work

| Problem | Numbers |
|---|---|
| The skip costs accuracy on long linked chains. It pulls the model towards cosine, which is weak there. | 4 hops, all linked: 33.5% to 24.1% |
| The skip hurt the plainest cosine-only model. | 48.6% without, 44.4% with |
| Two variants are unstable: one seed in three (raw + edge cosine) or two in three (cos4 + edge cosine, no skip) never learned to use the edges. | ranges 38.2 to 48.6 and 33.6 to 48.9 |
| The graph still costs accuracy when no gold passages are linked, though far less. | best models 31.7% to 35.0%, cosine 38.8% |
| No hybrid beats the cross-encoder beyond seed-to-seed spread. Better on val (81.9% against 80.6%), level on dev. | 66.4% [65.3, 67.0] against 66.2% |

### Against the targets set before running

| Target | Result | Met |
|---|---|---|
| Idea 1: cosine only ≥ today's GNN | 38.6% against 37.6% | yes |
| Idea 1: no early peak without raw vectors | epoch 30 in all three seeds | yes |
| Idea 2: GNN, none linked, back to about 39% | 36.9% | nearly |
| Idea 2: GNN, all linked, no lower than 52.1% | 55.3% | yes |
| Idea 2: GNN, 4 hops all linked, no lower than 33.3% | 24.1% | no |
| Idea 2: hybrid at least 66.2% | 65.2%; 66.4% with cosine-only inputs | level, not above |
| Idea 2: tied scores near 0 | 0.0% | yes |

### Limits

| Limit | Why it matters |
|---|---|
| One dataset | HotpotQA and 2Wiki have 10 passages, not 20, and different graphs |
| 14 variants were compared on dev | The best one's number is a little flattering. Val gives the same order (cosine 52.2%, today's GNN 46.0%, best 60.3%) |
| The hybrid still trains on cross-encoder scores for questions the cross-encoder trained on | Untouched here; may be why val gains do not reach dev |
| Why some seeds never use the edges is not diagnosed | |

## 1. Geometry GNN: cosines only, no raw vectors

### Context

| Step | What came up | Kind |
|---|---|---|
| 1 | Andrew asked why we rank by cosine and not by the length of the difference vector. Our vectors are scaled to length 1, so angle, cosine and straight-line distance all give the same ranking and the same graph. | math |
| 2 | The vectors sit on a sphere. Rotating every vector the same way changes no cosine, so the embedding is only defined up to a rotation and a single coordinate means nothing by itself. | math |
| 3 | So everything meaningful about one question and its 20 passages is the 21 × 21 table of pairwise cosines. | math |
| 4 | The GNN does not get that table. It gets the raw coordinates, and throws away most of the table (below). | read from the code |
| 5 | Full run: the GNN with no edges scores the same as plain cosine. Its val score peaks at epoch 3 of 30 and falls for 27 more while training loss keeps dropping. | measured |
| 6 | Andrew asked what there is to learn from the raw vector besides the cosine: "doesn't the rest have to be noise?" It is not noise. It identifies the passage. MuSiQue reuses each gold passage about 3.3 times in train, so "this passage tends to be gold" is learnable there and useless on dev, where no gold passage repeats. | measured (reuse), inferred (what is learned) |

What the GNN gets from the cosine table today:

| Part of the table | Today |
|---|---|
| Question to passage (20 numbers) | Given, one per node |
| Passage to passage (190 numbers) | Used to pick each passage's 3 nearest neighbours, then discarded. Edges carry no weight. |
| Not in the table: 768 raw coordinates per node | Given. About 197,000 first-layer weights read them. |

| Reranker | Dev | Val | Epoch kept |
|---|---|---|---|
| Cosine | 39.5% | 52.2% | not trained |
| GNN, no edges | 39.3% | 53.4% | 3 of 30 |
| GNN | 36.5% | 45.8% | 12 of 30 |

### The idea

Give the model only what a rotation cannot change.

| | Today | Geometry GNN |
|---|---|---|
| Node input | 768 raw coordinates + question cosine | question cosine only |
| Edge input | none | passage-to-passage cosine |
| First-layer weights | about 197,000 | a few hundred |
| Can memorise a passage | yes | no: it never sees which passage it is |
| Tied to one encoder's coordinates | yes | no |

### What would settle it

Three seeds each, same split, same training recipe.

| Result | Reading |
|---|---|
| Geometry GNN ≥ current GNN | The raw vectors were dead weight. Use the small model. |
| Geometry GNN < current GNN | The raw vectors carry something that does transfer. Find out what. |
| Geometry GNN, no edges ≈ cosine and best epoch is late, not epoch 3 | Memorisation was the reason for the early peak. |

### Open

| Question | Note |
|---|---|
| Is one number per node enough for attention to work with? | May need the passage's rank among the 20, or its cosine relative to the question's best passage. |
| Does feeding the angle, not the cosine, change anything? | Parked. |
| The vectors use only a small region of the sphere. Is that structure we are not using? | Parked. Not measured: the cosine between unrelated passages. |

## 2. Skip connection: own score + correction from the graph

### Context

| Step | What came up | Kind |
|---|---|---|
| 1 | Full run: the GNN is below plain cosine, and the hybrid is far below the cross-encoder score it is handed. Andrew: the graph adds information, so how can it be worse? Is it noise on average? | measured |
| 2 | What the model sees of its neighbours: each layer replaces a passage's values with a weighted average of its own and its neighbours'. There is no other path from a passage's inputs to its score. | read from the code |
| 3 | Most neighbours are distractors. Around a gold passage, about 4 in 5 are. | measured |
| 4 | The attention weights rank a passage's neighbours the same way whoever is listening, and edges carry no weight, so passages with the same neighbours get the same score. | read from the code; ties measured |
| 5 | Split by whether the gold passages are linked to each other: edges help when they are and wreck the score when they are not (below). | measured |
| 6 | Andrew: "it seems like there needs to be a residual stream, at the least." | |
| 7 | Refinement: the thing to protect is the passage's own evidence. For the GNN that is its question cosine. For the hybrid it is the cross-encoder score. | proposed |

| Edges in the graph (k = 3) | Share |
|---|---|
| gold to gold | 3.1% |
| gold to distractor | 22.6% |
| distractor to distractor | 74.3% |

| Gold passages | n | Cosine | Cross-encoder | GNN, no edges | GNN | Hybrid |
|---|---|---|---|---|---|---|
| all linked | 1,460 | 48.6% | 74.9% | 48.7% | **52.1%** | 56.4% |
| some linked | 550 | 15.6% | 44.2% | 14.4% | 10.4% | 27.6% |
| none linked | 407 | 38.8% | 64.6% | 39.6% | **16.0%** | 43.5% |
| 4 hops, all linked | 177 | 14.1% | 54.8% | 19.2% | **33.3%** | 29.4% |
| everything | 2,417 | 39.5% | 66.2% | 39.3% | 36.5% | 47.7% |

The GNN gives two or more passages exactly the same score in 39.1% of dev questions.

### The idea

![Today a passage's inputs reach its score only through two layers that average it with its neighbours. With a skip connection, the passage's own score bypasses both layers and is added to their output.](docs/diagrams/skip-connection.svg)

| Model | Own score (the bypass) | Falls back to |
|---|---|---|
| GNN | question cosine, times a learned scale | cosine, 39.5% |
| Hybrid | cross-encoder score | cross-encoder, 66.2% |

### What would settle it

Three seeds each. Judged on the linked / not linked table, recreated with `scripts/connectivity.py`.

| Row | Now | Target |
|---|---|---|
| GNN, none linked | 16.0% | about 39%, the no-edge level |
| GNN, all linked | 52.1% | no lower |
| GNN, 4 hops, all linked | 33.3% | no lower |
| Hybrid, everything | 47.7% | at least 66.2% |
| Questions with tied scores | 39.1% | near 0 |

### Open

| Question | Note |
|---|---|
| Why is the hybrid below the cross-encoder? | Not isolated. Either the neighbour average, or the cross-encoder's scores being better on the questions it trained on than on dev (known issue 1). A skip connection only addresses the first. |
| Start the correction at zero? | Then training begins exactly at the baseline. |
| Skip the whole 768-number vector, or only the score? | Only the score. Skipping the vector gives memorisation its own path (idea 1). |

## How the two fit

| | Idea 1 | Idea 2 |
|---|---|---|
| Problem | memorising passages | own evidence averaged away |
| Change | what goes in | how the output is put together |
| Independent? | yes | yes |

Together: score = question cosine + a correction computed from the cosine table alone.

One ladder on MuSiQue, three seeds a step, about 3 minutes a run on CPU:

| Step | Model |
|---|---|
| 0 | Current GNN and no-edge GNN (the baseline has only one seed today) |
| 1 | + skip connection |
| 2 | + passage-to-passage cosine on the edges |
| 3 | cosines only (idea 1) |
| 4 | skip connection on the hybrid |

## Smaller ideas raised alongside

| Idea | Fixes | Cost |
|---|---|---|
| Attention that depends on both passages (`GATv2Conv`) | tied scores | one-line swap |
| Question and passage vectors multiplied together as node input | the question entering through one number | about 10 minutes |
| A loss that ranks the 20 passages against each other | the loss scoring each passage alone while the metric is top-5 | small |
| Cross-encoder scores for train from a model that did not train on those questions | inflated scores in hybrid training | 50 minutes to 4 hours of compute |
| A second cross-encoder epoch | unknown; one epoch may not be converged | about an hour on MuSiQue |

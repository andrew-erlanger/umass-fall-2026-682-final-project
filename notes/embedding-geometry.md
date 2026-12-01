# Embedding geometry: questions and where we got to

Notes from a side discussion on 28 Nov 2026. Each item is marked **math** (established),
**observed** (seen in our code or small run), or **hypothesis** (not tested).

## 1. Why cosine, and not the length of the difference vector?

- **observed** Our embeddings are scaled to length 1 before caching (`normalize_embeddings=True` in `embed.py`).
- **math** For unit vectors every common measure is a function of the angle θ, so all give the same ranking and the same kNN graph.

| Measure | As a function of θ |
|---|---|
| Geodesic distance on the sphere | θ |
| Cosine similarity (= dot product) | cos θ |
| Euclidean distance (the chord) | 2·sin(θ/2), and ‖a − b‖² = 2 − 2·cos θ |

- They differ only if a model uses the value, not the order. The GNN gets cos θ as a node feature.

## 2. What normalising does

- **math** x ↦ x/‖x‖ collapses each ray from the origin to one point on the unit sphere. Radial information is gone.
- **math** BGE is trained with a contrastive loss on normalised vectors, so vector length was never a trained signal.
- **hypothesis** Raw length tends to track passage length and word frequency in text encoders. Not measured for BGE.
- Direction is not free of length effects: a long multi-topic passage points between its topics.

## 3. Symmetry

- **math** The sphere S⁷⁶⁷ is not a group (only S⁰, S¹, S³ are). It is a homogeneous space, O(d)/O(d−1).
- **math** cos(Ra, Rb) = cos(a, b) for any rotation or reflection R. The embedding is defined only up to a global rotation, so single coordinates mean nothing.
- This is invariance of the score. The encoder is not equivariant to anything: no group acts on text.

| Component | Rotation-invariant? |
|---|---|
| Cosine baseline | Yes |
| kNN graph construction | Yes |
| Trained GNN / hybrid | No. First layer is a learned linear map on raw coordinates, so a checkpoint is tied to one encoder's basis. |
| Cross-encoder | Not applicable. Takes raw text. |

- **observed** GNN and hybrid checkpoints record their encoder and refuse to load against another.
- Consequence: we train "a GNN on top of BGE-base", not a general-purpose reranker. The recipe transfers; the weights do not.

## 4. Compactness and curvature

- **math** A uniform distribution exists on a sphere, not on ℝᵈ. Contrastive training can be read as alignment of matched pairs plus uniformity over the sphere (Wang and Isola, 2020).
- **math** Cosines are bounded in [−1, 1], which is why contrastive losses need a temperature.
- **math** In 768 dimensions two random directions have cosine with standard deviation ≈ 1/√768 ≈ 0.036.
- **hypothesis** Positive curvature suits clusters; trees and chains embed better in hyperbolic space. A multi-hop chain is closer to a tree. Out of scope for this project.

## 5. Why the vectors use only a small region of the sphere

- **hypothesis** Text has far fewer real degrees of freedom than 768, so vectors lie on a thin sheet.
- **hypothesis** Transformer embeddings share a large common component, so they lean the same way.
- The unused regions are empty, not noise. No decoder maps a point back to text.
- **Not measured:** our only evidence is question-to-passage cosines of 0.2–0.8, and those pairs are on related topics. The real test is the cosine between unrelated passages.

## 6. What this suggests for the project

Everything rotation-invariant about a question and its candidates is the table of pairwise cosines (21 × 21 for MuSiQue).

| Part of the table | What the GNN gets today |
|---|---|
| Question-to-passage | Given: one number per node |
| Passage-to-passage | Used to pick edges, then discarded. Edges are unweighted. |
| (not in the table) | 768 raw coordinates per node, about 200,000 first-layer weights |

- **hypothesis / ablation** Train a GNN on invariants only: question cosine as node feature, passage-to-passage cosine as edge weight, no raw coordinates. Equal or better means the raw vectors were dead weight.
- **observed** With the current layer, passages with the same neighbours get exactly the same score (6 of 6 pairs in the worked examples). Edge weights would break those ties.

## 7. Parked, unanswered

- Does low intrinsic dimension mean the encoding is ineffective, or that there is structure we are not using?
- What is the cosine between unrelated passages in our data (anisotropy check)?
- Would feeding the GNN θ or the chord, not cos θ, change anything?

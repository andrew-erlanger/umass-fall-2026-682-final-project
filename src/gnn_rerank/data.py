"""Dataset loaders.

Each loader returns a ``DatasetDict`` with ``train`` and ``dev`` splits, every
row normalized to one shared schema::

    {
        "question_id": str,
        "question": str,
        "answer": str,
        "answer_aliases": list[str],
        "passages": [{"doc_id": str, "title": str, "text": str, "is_supporting": bool}],
        "gold_support_ids": list[str],
        "dataset": str,
        "question_type": str,   # hotpotqa: bridge / comparison; 2wiki: its type field; musique: 2hop / 3hop / 4hop
        "hops": int,            # reasoning hops: musique from its id, otherwise the number of gold passages
    }

``doc_id`` is ``"<question_id>_<i>"``, unique across the whole dataset.
The official test sets are unlabeled, so ``dev`` serves as our test set and
``split_train_val`` carves a validation set out of ``train``. The validation set
has to relate to train the way dev does. MuSiQue reuses gold passages across its
training questions but shares none between train and dev, so its validation set
holds out whole groups of questions that share a gold passage (``GROUPED_VAL``).

Pass ``limit=N`` to any loader to stream only the first N questions per split
instead of downloading the full dataset (for smoke tests and debugging).

None of these datasets are gated: no Hugging Face token is needed.
"""

from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable

from datasets import Dataset, DatasetDict, load_dataset

HOTPOTQA_REPO = "hotpotqa/hotpot_qa"
MUSIQUE_REPO = "bdsaglam/musique"
TWOWIKI_REPO = "framolfese/2WikiMultihopQA"


def _passage(qid: str, i: int, title: str, text: str, supporting: bool) -> dict:
    return {"doc_id": f"{qid}_{i}", "title": title, "text": text, "is_supporting": supporting}


def _row(
    qid: str, question: str, answer: str, aliases: list[str], passages: list[dict], dataset: str,
    question_type: str = "unknown", hops: int | None = None,
) -> dict:
    gold = [p["doc_id"] for p in passages if p["is_supporting"]]
    return {
        "question_id": qid,
        "question": question,
        "answer": answer,
        "answer_aliases": aliases,
        "passages": passages,
        "gold_support_ids": gold,
        "dataset": dataset,
        "question_type": question_type or "unknown",
        "hops": hops if hops is not None else len(gold),
    }


def _normalize_wiki_style(ex: dict, dataset: str) -> dict:
    """HotpotQA and 2Wiki share a format: 10 titled paragraphs given as sentence
    lists, and supporting facts given as (title, sentence index) pairs."""
    gold_titles = set(ex["supporting_facts"]["title"])
    ctx = ex["context"]
    passages = [
        _passage(ex["id"], i, title, " ".join(s.strip() for s in sents), title in gold_titles)
        for i, (title, sents) in enumerate(zip(ctx["title"], ctx["sentences"]))
    ]
    return _row(ex["id"], ex["question"], ex["answer"], [], passages, dataset, question_type=ex.get("type") or "unknown")


def _musique_hops(ex: dict) -> int:
    """MuSiQue ids start with the hop count ("2hop__…", "3hop1__…", "4hop3__…");
    fall back to the length of the question decomposition."""
    m = re.match(r"(\d)hop", ex["id"])
    return int(m.group(1)) if m else len(ex.get("question_decomposition") or [])


def _normalize_musique(ex: dict) -> dict:
    passages = [
        _passage(ex["id"], i, p["title"], p["paragraph_text"], p["is_supporting"])
        for i, p in enumerate(ex["paragraphs"])
    ]
    hops = _musique_hops(ex)
    return _row(
        ex["id"], ex["question"], ex["answer"], list(ex["answer_aliases"]), passages, "musique",
        question_type=f"{hops}hop", hops=hops,
    )


def _finish(raw: DatasetDict, fn: Callable[[dict], dict]) -> DatasetDict:
    return DatasetDict(
        {split: ds.map(fn, remove_columns=ds.column_names, desc=f"normalize {split}") for split, ds in raw.items()}
    )


def _load_raw(repo: str, splits: dict[str, str], limit: int | None, **kwargs) -> DatasetDict:
    """Load ``{our_split: their_split}``; with ``limit``, stream just the first rows."""
    if limit is None:
        raw = load_dataset(repo, **kwargs)
        return DatasetDict({ours: raw[theirs] for ours, theirs in splits.items()})
    return DatasetDict(
        {
            ours: Dataset.from_list(list(load_dataset(repo, split=theirs, streaming=True, **kwargs).take(limit)))
            for ours, theirs in splits.items()
        }
    )


def load_hotpotqa(limit: int | None = None) -> DatasetDict:
    """HotpotQA, distractor setting: 2 gold + 8 distractor paragraphs per question."""
    raw = _load_raw(HOTPOTQA_REPO, {"train": "train", "dev": "validation"}, limit, name="distractor")
    return _finish(raw, lambda ex: _normalize_wiki_style(ex, "hotpotqa"))


def load_2wiki(limit: int | None = None) -> DatasetDict:
    """2WikiMultiHopQA: 10 paragraphs per question, 2-4 of them supporting."""
    raw = _load_raw(TWOWIKI_REPO, {"train": "train", "dev": "validation"}, limit)
    return _finish(raw, lambda ex: _normalize_wiki_style(ex, "2wiki"))


def load_musique(limit: int | None = None) -> DatasetDict:
    """MuSiQue-Ans (answerable subset): 20 paragraphs per question, 2-4 hops."""
    files = {"train": "musique_ans_v1.0_train.jsonl", "dev": "musique_ans_v1.0_dev.jsonl"}
    raw = _load_raw(MUSIQUE_REPO, {"train": "train", "dev": "dev"}, limit, data_files=files)
    return _finish(raw, _normalize_musique)


LOADERS: dict[str, Callable[..., DatasetDict]] = {
    "hotpotqa": load_hotpotqa,
    "2wiki": load_2wiki,
    "musique": load_musique,
}


def load(name: str, limit: int | None = None) -> DatasetDict:
    """Load a dataset by name: one of ``hotpotqa``, ``2wiki``, ``musique``."""
    if name not in LOADERS:
        raise ValueError(f"unknown dataset {name!r}; expected one of {sorted(LOADERS)}")
    return LOADERS[name](limit=limit)


# Datasets whose dev set shares no gold passages with train. Measured on the
# full data, 28 Nov 2026: the share of gold passages that are also gold for some
# training question is 0% in MuSiQue dev, 59% in HotpotQA dev, 68% in 2Wiki dev.
# A random 10% of train gives 82%, 59% and 66%: right for the last two, a leak
# for MuSiQue, where it rewards a model for memorising which passages are gold.
GROUPED_VAL = frozenset({"musique"})


def gold_keys(ds: Dataset) -> list[list[tuple[str, str]]]:
    """Per question, the (title, text) of each gold passage: what "the same passage" means here."""
    return [
        [(p["title"], p["text"]) for p in passages if p["doc_id"] in set(gold)]
        for passages, gold in zip(ds["passages"], ds["gold_support_ids"])
    ]


def gold_overlap(train: Dataset, other: Dataset) -> float:
    """Share of ``other``'s gold passages that are also gold for some question in ``train``."""
    seen = {key for keys in gold_keys(train) for key in keys}
    theirs = [key for keys in gold_keys(other) for key in keys]
    return sum(key in seen for key in theirs) / len(theirs) if theirs else 0.0


def gold_groups(ds: Dataset) -> list[int]:
    """A group id per question; questions that share a gold passage, directly or through a chain, share an id."""
    keys = gold_keys(ds)
    parent = list(range(len(keys)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first: dict[tuple[str, str], int] = {}
    for i, question in enumerate(keys):
        for key in question:
            if key in first:
                parent[find(i)] = find(first[key])
            else:
                first[key] = i
    return [find(i) for i in range(len(keys))]


def split_train_val(
    ds: DatasetDict, val_fraction: float = 0.1, seed: int = 682, grouped: bool | None = None
) -> DatasetDict:
    """Split ``train`` into ``train``/``val``; ``dev`` is kept as the test set.

    ``grouped=True`` keeps every group of questions that share a gold passage on
    one side, so no gold passage of ``val`` is gold anywhere in ``train``, and
    gives ``val`` the same mix of hop counts as ``train``. The default follows
    ``GROUPED_VAL``, read from the rows' ``dataset`` column.
    """
    train = ds["train"]
    if grouped is None:
        grouped = "dataset" in train.column_names and len(train) > 0 and train[0]["dataset"] in GROUPED_VAL
    if not grouped:
        parts = train.train_test_split(test_size=val_fraction, seed=seed)
        return DatasetDict({"train": parts["train"], "val": parts["test"], "dev": ds["dev"]})

    members: dict[int, list[int]] = defaultdict(list)
    for i, group in enumerate(gold_groups(train)):
        members[group].append(i)
    # Questions with more hops have more gold passages and so sit in larger groups.
    # Filling a quota per hop count keeps val's mix of hops the same as train's.
    hops = train["hops"] if "hops" in train.column_names else [0] * len(train)
    target = max(1, round(len(train) * val_fraction))
    quota = {h: round(target * n / len(train)) for h, n in Counter(hops).items()}
    rng = random.Random(seed)
    order = sorted(members)
    rng.shuffle(order)
    val: list[int] = []
    for group in order:  # whole groups, in random order, skipping any that would overfill a quota
        need = Counter(hops[i] for i in members[group])
        if all(n <= quota[h] for h, n in need.items()):
            val.extend(members[group])
            for h, n in need.items():
                quota[h] -= n
    if not val:
        raise ValueError(
            f"no group of questions sharing gold passages fits a validation set of {target}; "
            "raise val_fraction or load more questions"
        )
    held_out = set(val)
    rest = [i for i in range(len(train)) if i not in held_out]
    rng.shuffle(rest)
    rng.shuffle(val)
    return DatasetDict({"train": train.select(rest), "val": train.select(val), "dev": ds["dev"]})

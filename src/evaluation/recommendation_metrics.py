"""Recommendation ranking, retrieval, coverage, and popularity-bias evaluation metrics."""

from __future__ import annotations

import math
from collections import Counter
from typing import Mapping, Sequence

from src.evaluation.coveo_metrics import f1_at_k, mrr_at_k


def recall_at_k(preds: Sequence[Sequence[str]], labels: Sequence[Sequence[str]], k: int) -> float:
    """Mean fraction of ground-truth subsequent items retrieved in top-k."""
    if not labels:
        raise ValueError("labels must be non-empty")
    scores: list[float] = []
    for p, l in zip(preds, labels):
        if not l:
            scores.append(0.0)
            continue
        label_set = set(l)
        hits = len(set(p[:k]).intersection(label_set))
        scores.append(hits / len(label_set))
    return sum(scores) / len(labels)


def precision_at_k(preds: Sequence[Sequence[str]], labels: Sequence[Sequence[str]], k: int) -> float:
    """Mean fraction of top-k recommended items that are relevant."""
    if not labels:
        raise ValueError("labels must be non-empty")
    scores = [
        len(set(p[:k]).intersection(set(l))) / k
        for p, l in zip(preds, labels)
    ]
    return sum(scores) / len(labels)


def ndcg_at_k(preds: Sequence[Sequence[str]], labels: Sequence[Sequence[str]], k: int = 20) -> float:
    """Mean binary-relevance Normalized Discounted Cumulative Gain@k."""
    if not labels:
        raise ValueError("labels must be non-empty")
    ndcgs: list[float] = []
    for p, l in zip(preds, labels):
        label_set = set(l)
        if not label_set:
            ndcgs.append(0.0)
            continue
        dcg = 0.0
        seen: set[str] = set()
        for rank, item in enumerate(p[:k], start=1):
            if item in label_set and item not in seen:
                dcg += 1.0 / math.log2(rank + 1)
                seen.add(item)
        ideal_hits = min(len(label_set), k)
        idcg = sum(1.0 / math.log2(r + 1) for r in range(1, ideal_hits + 1))
        ndcgs.append(dcg / idcg if idcg > 0 else 0.0)
    return sum(ndcgs) / len(labels)


def map_at_k(preds: Sequence[Sequence[str]], labels: Sequence[Sequence[str]], k: int = 20) -> float:
    """Mean Average Precision@k over relevant subsequent items."""
    if not labels:
        raise ValueError("labels must be non-empty")
    aps: list[float] = []
    for p, l in zip(preds, labels):
        label_set = set(l)
        if not label_set:
            aps.append(0.0)
            continue
        hits = 0
        sum_prec = 0.0
        seen: set[str] = set()
        for rank, item in enumerate(p[:k], start=1):
            if item in label_set and item not in seen:
                hits += 1
                sum_prec += hits / rank
                seen.add(item)
        aps.append(sum_prec / min(len(label_set), k))
    return sum(aps) / len(labels)


def coverage_at_k(
    preds: Sequence[Sequence[str]],
    catalog_size: int,
    k: int = 20,
) -> float:
    """Fraction of catalog SKUs appearing at least once in top-k recommendations."""
    if catalog_size <= 0:
        return 0.0
    unique_recs = {item for p in preds for item in p[:k]}
    return len(unique_recs) / catalog_size


def popularity_bias_at_k(
    preds: Sequence[Sequence[str]],
    train_item_counts: Mapping[str, int],
    k: int = 20,
) -> dict[str, float]:
    """Measure concentration and mean training-frequency of recommended top-k items."""
    total_train_events = sum(train_item_counts.values()) or 1
    rec_counter: Counter[str] = Counter()
    rel_freqs: list[float] = []
    for p in preds:
        for item in p[:k]:
            rec_counter[item] += 1
            rel_freqs.append(train_item_counts.get(item, 0) / total_train_events)

    total_recs = sum(rec_counter.values()) or 1
    top10_share = sum(cnt for _, cnt in rec_counter.most_common(10)) / total_recs
    mean_rel_freq = sum(rel_freqs) / len(rel_freqs) if rel_freqs else 0.0
    return {
        "mean_train_relative_freq": round(float(mean_rel_freq), 6),
        "top10_rec_concentration": round(float(top10_share), 6),
        "unique_items_recommended": len(rec_counter),
    }


def evaluate_recommendations(
    preds: Sequence[Sequence[str]],
    next_item_labels: Sequence[Sequence[str]],
    subsequent_labels: Sequence[Sequence[str]],
    catalog_size: int,
    train_item_counts: Mapping[str, int],
) -> dict[str, float | int | dict[str, float]]:
    """Compute official Coveo metrics (MRR@20, F1@20) and full Section 24 diagnostics."""
    return {
        "n_examples": len(preds),
        "mrr_at_20": round(mrr_at_k(preds, next_item_labels, top_k=20), 6),
        "f1_at_20": round(f1_at_k(preds, subsequent_labels, top_k=20), 6),
        "recall_at_5": round(recall_at_k(preds, subsequent_labels, k=5), 6),
        "recall_at_10": round(recall_at_k(preds, subsequent_labels, k=10), 6),
        "recall_at_20": round(recall_at_k(preds, subsequent_labels, k=20), 6),
        "precision_at_5": round(precision_at_k(preds, subsequent_labels, k=5), 6),
        "precision_at_10": round(precision_at_k(preds, subsequent_labels, k=10), 6),
        "ndcg_at_20": round(ndcg_at_k(preds, subsequent_labels, k=20), 6),
        "map_at_20": round(map_at_k(preds, subsequent_labels, k=20), 6),
        "coverage_at_20": round(coverage_at_k(preds, catalog_size=catalog_size, k=20), 6),
        "popularity_bias_at_20": popularity_bias_at_k(preds, train_item_counts, k=20),
    }

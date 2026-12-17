"""Reproduction of Coveo SIGIR eCommerce 2021 official evaluation metrics."""

from __future__ import annotations

from collections import defaultdict
from typing import Sequence

OFFICIAL_CART_WEIGHTS: dict[int, float] = {
    0: 1.0,
    2: 0.9,
    4: 0.8,
    6: 0.7,
    8: 0.6,
    10: 0.5,
}


def mrr_at_k(preds: Sequence[Sequence[str]], labels: Sequence[Sequence[str]], top_k: int = 20) -> float:
    """Mean Reciprocal Rank@K for next-item recommendation (Coveo `next_item_metric`)."""
    if not labels:
        raise ValueError("labels must be non-empty")
    if len(preds) != len(labels):
        raise ValueError("preds and labels must have equal length")

    reciprocal_ranks: list[float] = []
    for pred_list, label_list in zip(preds, labels):
        top_preds = list(pred_list)[:top_k]
        if not label_list:
            reciprocal_ranks.append(0.0)
            continue
        next_item = label_list[0]
        if next_item in top_preds:
            reciprocal_ranks.append(1.0 / (top_preds.index(next_item) + 1))
        else:
            reciprocal_ranks.append(0.0)
    return sum(reciprocal_ranks) / len(labels)


def f1_at_k(preds: Sequence[Sequence[str]], labels: Sequence[Sequence[str]], top_k: int = 20) -> float:
    """Average per-example F1@K over subsequent-item targets (Coveo `subsequent_items_metric`)."""
    if not labels:
        raise ValueError("labels must be non-empty")
    if len(preds) != len(labels):
        raise ValueError("preds and labels must have equal length")

    scores: list[float] = []
    for pred_list, label_list in zip(preds, labels):
        top_preds = list(pred_list)[:top_k]
        label_set = set(label_list)
        hits = len(set(top_preds).intersection(label_set))
        precision = hits / top_k
        recall = hits / len(label_set) if label_set else 0.0
        f1 = (2.0 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        scores.append(f1)
    return sum(scores) / len(labels)


def weighted_micro_f1(
    preds: Sequence[int],
    labels: Sequence[int],
    nb_after_add: Sequence[int],
    weights: dict[int, float] | None = None,
) -> float:
    """Official Coveo cart abandonment metric: unnormalized weighted sum of checkpoint accuracies.

    Note: In Coveo's `evaluation/evaluation.py`, single-label `micro_f1` per checkpoint
    equals `num_correct / count`, and the final score is a weighted SUM (max 4.5 when
    all 6 checkpoints `[0, 2, 4, 6, 8, 10]` are present), not a normalized average.
    """
    active_weights = weights if weights is not None else OFFICIAL_CART_WEIGHTS
    if not labels:
        raise ValueError("labels must be non-empty")
    if not (len(preds) == len(labels) == len(nb_after_add)):
        raise ValueError("preds, labels, and nb_after_add must have equal length")
    if not all(n in active_weights for n in nb_after_add):
        raise ValueError(f"Unsupported checkpoint in nb_after_add; allowed: {sorted(active_weights)}")

    grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for pred, label, n in zip(preds, labels, nb_after_add):
        grouped[n].append((int(pred), int(label)))

    weighted_sum = 0.0
    for n, pairs in grouped.items():
        correct = sum(1 for p, y in pairs if p == y)
        micro_f1 = correct / len(pairs)
        weighted_sum += micro_f1 * active_weights[n]
    return weighted_sum


def checkpoint_accuracy_breakdown(
    preds: Sequence[int],
    labels: Sequence[int],
    nb_after_add: Sequence[int],
) -> dict[int, float]:
    """Return per-checkpoint accuracy/micro-F1 for diagnostic inspection."""
    grouped: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for pred, label, n in zip(preds, labels, nb_after_add):
        grouped[n].append((int(pred), int(label)))
    return {
        n: sum(1 for p, y in pairs if p == y) / len(pairs)
        for n, pairs in sorted(grouped.items())
    }

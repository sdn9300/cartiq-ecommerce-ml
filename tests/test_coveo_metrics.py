"""Unit tests verifying parity with Coveo SIGIR 2021 evaluation metrics."""

from __future__ import annotations

import pytest

from src.evaluation.coveo_metrics import (
    checkpoint_accuracy_breakdown,
    f1_at_k,
    mrr_at_k,
    weighted_micro_f1,
)


def test_mrr_at_k_matches_coveo_definition() -> None:
    preds = [
        ["sku_2", "sku_1", "sku_3"],  # rank 2 -> 0.5
        ["sku_1", "sku_2"],           # rank 1 -> 1.0
        ["sku_9", "sku_8"],           # miss   -> 0.0
    ]
    labels = [
        ["sku_1", "sku_3"],
        ["sku_1"],
        ["sku_4"],
    ]
    assert mrr_at_k(preds, labels, top_k=20) == pytest.approx((0.5 + 1.0 + 0.0) / 3.0)


def test_f1_at_k_uses_fixed_top_k_denominator_for_precision() -> None:
    # Coveo evaluation.py divides precision by topK even when prediction list is shorter
    preds = [["a", "b"]]
    labels = [["a", "c"]]
    # hits=1, precision=1/20=0.05, recall=1/2=0.5 -> f1 = 2*0.05*0.5 / 0.55
    expected = (2 * (1 / 20) * (1 / 2)) / ((1 / 20) + (1 / 2))
    assert f1_at_k(preds, labels, top_k=20) == pytest.approx(expected)


def test_weighted_micro_f1_is_weighted_sum_with_max_4_5() -> None:
    # Perfect predictions across all 6 checkpoints -> 1.0 + 0.9 + 0.8 + 0.7 + 0.6 + 0.5 = 4.5
    nb_after_add = [0, 2, 4, 6, 8, 10]
    preds = [1, 0, 1, 0, 1, 0]
    labels = [1, 0, 1, 0, 1, 0]
    assert weighted_micro_f1(preds, labels, nb_after_add) == pytest.approx(4.5)

    # Partial accuracy check: at checkpoint 0 (weight 1.0) 1/2 correct -> 0.5; at checkpoint 2 (weight 0.9) 2/2 -> 0.9
    score = weighted_micro_f1([1, 0, 1, 0], [1, 1, 1, 0], [0, 0, 2, 2])
    assert score == pytest.approx(0.5 * 1.0 + 1.0 * 0.9)
    breakdown = checkpoint_accuracy_breakdown([1, 0, 1, 0], [1, 1, 1, 0], [0, 0, 2, 2])
    assert breakdown == {0: 0.5, 2: 1.0}

"""Unit tests for Phase 8 holdout evaluation, bootstrap CIs, and adversarial validation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from src.data.silver_etl import run_silver_pipeline
from src.evaluation.holdout_eval import (
    run_adversarial_validation,
    run_final_holdout_evaluation,
    session_bootstrap_purchase_cis,
    session_bootstrap_rec_cis,
)
from src.features.gold_rec_pipeline import build_gold_recommendation_dataset
from src.models.purchase_intent.features import (
    BOOLEAN_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
)
from src.models.purchase_intent.train_advanced import train_and_select_advanced_model
from src.models.recommender.advanced import train_and_benchmark_advanced_recommenders
from src.models.recommender.baselines import train_and_benchmark_recommender_baselines

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SQL_DIR = PROJECT_ROOT / "sql"


def test_session_bootstrap_cis_return_ordered_bounds() -> None:
    sids = np.array(["s1", "s1", "s2", "s2", "s3", "s3", "s4", "s4"])
    y = np.array([1, 1, 0, 0, 1, 0, 0, 0], dtype=np.int8)
    p = np.array([0.8, 0.7, 0.2, 0.1, 0.6, 0.4, 0.1, 0.2])
    cp = np.array([0, 2, 0, 2, 0, 2, 0, 2])

    cis = session_bootstrap_purchase_cis(sids, y, p, cp, n_boot=30, seed=42)
    assert cis["roc_auc"]["ci_low_95"] <= cis["roc_auc"]["mean"] <= cis["roc_auc"]["ci_high_95"]

    rec_cis = session_bootstrap_rec_cis(
        preds=[["a", "b"], ["c", "d"], ["e", "f"]],
        next_labels=[["a"], ["d"], ["x"]],
        sub_labels=[["a"], ["d"], ["x"]],
        n_boot=30,
        seed=42,
    )
    assert rec_cis["mrr_at_20"]["ci_low_95"] <= rec_cis["mrr_at_20"]["mean"] <= rec_cis["mrr_at_20"]["ci_high_95"]


def test_end_to_end_phase8_holdout_evaluation(tmp_path: Path) -> None:
    rng = np.random.default_rng(12)
    raw_dir = tmp_path / "raw"
    silver_dir = tmp_path / "silver"
    gold_dir = tmp_path / "gold"
    models_root = tmp_path / "models"
    report_dir = tmp_path / "reports"
    raw_dir.mkdir()

    # 1. Build synthetic Gold cart dataset with train, val, and test partitions
    n_tr, n_va, n_te = 180, 60, 60
    total = n_tr + n_va + n_te
    cart_rows: dict[str, list] = {
        "session_id_hash": [f"sess_{i // 2}" for i in range(total)],
        "target_product_sku": [f"sku_{i % 6}" for i in range(total)],
        "first_add_timestamp_ms": [1_550_000_000_000 + i * 1000 for i in range(total)],
        "checkpoint": [int([0, 2, 4, 6, 8, 10][i % 6]) for i in range(total)],
        "split_assignment": ["train"] * n_tr + ["val"] * n_va + ["test"] * n_te,
        "has_timestamp_tie": [False] * total,
    }
    sig = rng.normal(0.0, 1.0, size=total)
    y = (sig > 0.5).astype(int)
    cart_rows["sku_purchase_target"] = y.tolist()
    cart_rows["session_purchase_target"] = y.tolist()
    for col in NUMERIC_FEATURES:
        cart_rows[col] = cart_rows["checkpoint"] if col == "events_after_first_add" else [float(rng.integers(0, 10)) for _ in range(total)]
    for col in BOOLEAN_FEATURES:
        cart_rows[col] = [bool(i % 2 == 0) for i in range(total)]
    for col in CATEGORICAL_FEATURES:
        cart_rows[col] = [f"cat_{i % 3}" for i in range(total)]

    gold_cart_pq = gold_dir / "fact_cart_prediction.parquet"
    gold_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pydict(cart_rows), gold_cart_pq)

    train_and_select_advanced_model(
        gold_parquet=gold_cart_pq,
        model_dir=models_root / "purchase_intent",
        report_dir=report_dir,
        shap_sample_size=20,
        cv_splits=2,
        save_artifacts=True,
    )

    # 2. Build synthetic Silver + Gold recommendation dataset and models
    skus = [f"{i}" * 64 for i in range(1, 7)]
    url1 = "9" * 64
    b_lines = ["session_id_hash,event_type,product_action,product_sku_hash,server_timestamp_epoch_ms,hashed_url"]
    for i in range(36):
        sid = f"{i:064x}"
        grp = [skus[0], skus[1], skus[2]] if i % 2 == 0 else [skus[3], skus[4], skus[5]]
        b_lines.append(f"{sid},event_product,detail,{grp[0]},1000,{url1}")
        b_lines.append(f"{sid},event_product,add,{grp[1]},2000,{url1}")
        b_lines.append(f"{sid},event_product,purchase,{grp[2]},3000,{url1}")
    (raw_dir / "browsing_train.csv").write_text("\n".join(b_lines) + "\n", encoding="utf-8")

    vec50 = json.dumps([1.0] + [0.0] * 49)
    (raw_dir / "search_train.csv").write_text(
        "session_id_hash,query_vector,clicked_skus_hash,product_skus_hash,server_timestamp_epoch_ms\n"
        + f'{"0"*64},"{vec50}","[\'{skus[0]}\']","[\'{skus[0]}\']",500\n',
        encoding="utf-8",
    )
    (raw_dir / "sku_to_content.csv").write_text(
        "product_sku_hash,description_vector,category_hash,image_vector,price_bucket\n"
        + "\n".join(f'{s},"{vec50}",cat1/cat2,"{vec50}",5.0' for s in skus)
        + "\n",
        encoding="utf-8",
    )
    run_silver_pipeline(raw_dir, silver_dir, SQL_DIR, force=True)
    build_gold_recommendation_dataset(silver_dir, gold_dir, report_dir, seed=42)
    gold_rec_pq = gold_dir / "fact_recommendation_example.parquet"
    train_and_benchmark_recommender_baselines(
        silver_dir, gold_rec_pq, models_root / "recommender", report_dir, seed=42, save_artifacts=True
    )
    train_and_benchmark_advanced_recommenders(
        silver_dir, gold_rec_pq, models_root / "recommender", report_dir, seed=42, save_artifacts=True
    )

    # 3. Run Phase 8 holdout evaluation
    summary = run_final_holdout_evaluation(
        gold_cart_parquet=gold_cart_pq,
        gold_rec_parquet=gold_rec_pq,
        models_root=models_root,
        report_dir=report_dir,
        n_boot=20,
        seed=42,
    )
    assert summary["test_partition_summary"]["purchase_intent_test_snapshots"] == n_te
    assert len(summary["purchase_intent_ablations_val"]) == 6
    assert len(summary["recommender_holdout"]["models"]) == 3
    assert 0.0 <= summary["adversarial_validation"]["cv_roc_auc_mean"] <= 1.0
    assert (report_dir / "evaluation_report.md").exists()
    assert (report_dir / "model_card.md").exists()

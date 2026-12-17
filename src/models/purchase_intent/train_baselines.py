"""Phase 4 Purchase Intent baseline model training, benchmarking, and reporting."""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.evaluation.classification_metrics import evaluate_probabilistic_classifier
from src.models.purchase_intent.features import (
    ALL_FEATURE_COLUMNS,
    build_preprocessor,
    get_transformed_feature_names,
    load_gold_split,
)


def _extract_top_features(model_name: str, pipeline: Pipeline, top_n: int = 12) -> list[dict[str, Any]]:
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    feat_names = get_transformed_feature_names(preprocessor)

    if hasattr(estimator, "coef_"):
        coefs = estimator.coef_.ravel()
        order = np.argsort(np.abs(coefs))[::-1][:top_n]
        return [
            {
                "feature": feat_names[i],
                "importance": round(float(abs(coefs[i])), 6),
                "signed_coef": round(float(coefs[i]), 6),
            }
            for i in order
        ]
    if hasattr(estimator, "feature_importances_"):
        imps = estimator.feature_importances_
        order = np.argsort(imps)[::-1][:top_n]
        return [
            {
                "feature": feat_names[i],
                "importance": round(float(imps[i]), 6),
            }
            for i in order
            if imps[i] > 0
        ]
    return []


def _build_baseline_specs(random_state: int = 42) -> list[tuple[str, bool, object]]:
    return [
        (
            "dummy_most_frequent",
            False,
            DummyClassifier(strategy="most_frequent"),
        ),
        (
            "logistic_regression",
            True,
            LogisticRegression(max_iter=1000, C=1.0, random_state=random_state),
        ),
        (
            "logistic_regression_balanced",
            True,
            LogisticRegression(
                max_iter=1000, C=1.0, class_weight="balanced", random_state=random_state
            ),
        ),
        (
            "decision_tree",
            False,
            DecisionTreeClassifier(
                max_depth=8, min_samples_leaf=200, random_state=random_state
            ),
        ),
        (
            "random_forest",
            False,
            RandomForestClassifier(
                n_estimators=100,
                max_depth=14,
                min_samples_leaf=50,
                max_samples=0.5,
                n_jobs=2,
                random_state=42 if random_state is None else random_state,
            ),
        ),
    ]


def train_and_benchmark_baselines(
    gold_parquet: Path,
    model_dir: Path,
    report_dir: Path,
    random_state: int = 42,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Train all Phase 4 baseline models on train split and evaluate exclusively on val split."""
    if not gold_parquet.exists():
        raise FileNotFoundError(f"Gold dataset not found: {gold_parquet}")

    print("[Phase 4] Loading train and validation splits from Gold Parquet...", flush=True)
    X_train, y_train, _ = load_gold_split(gold_parquet, "train")
    X_val, y_val, cp_val = load_gold_split(gold_parquet, "val")

    model_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for name, scale_num, estimator in _build_baseline_specs(random_state=random_state):
        print(f"[Phase 4] Training {name} on {len(X_train):,} rows...", flush=True)
        t0 = time.perf_counter()
        pipe = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=scale_num)),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        train_sec = round(time.perf_counter() - t0, 3)

        t1 = time.perf_counter()
        val_probs = pipe.predict_proba(X_val)[:, 1]
        infer_sec = round(time.perf_counter() - t1, 3)

        metrics = evaluate_probabilistic_classifier(y_val.to_numpy(), val_probs, cp_val.to_numpy())
        top_features = _extract_top_features(name, pipe, top_n=12)

        artifact_path = model_dir / f"{name}.joblib"
        if save_artifacts:
            joblib.dump(pipe, artifact_path)

        results.append(
            {
                "model_name": name,
                "train_seconds": train_sec,
                "val_inference_seconds": infer_sec,
                "artifact_path": artifact_path.as_posix() if save_artifacts else None,
                "validation_metrics": metrics,
                "top_features": top_features,
            }
        )
        print(
            f"  -> {name}: PR-AUC={metrics['pr_auc']:.4f}, ROC-AUC={metrics['roc_auc']:.4f}, "
            f"LogLoss={metrics['log_loss']:.4f}, CoveoW-F1@0.50={metrics['at_0_50']['coveo_weighted_micro_f1']:.4f}",
            flush=True,
        )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "gold_parquet": gold_parquet.as_posix(),
        "evaluation_split": "val",
        "test_split_touched": False,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "train_positive_rate": round(float(y_train.mean()), 6),
        "val_positive_rate": round(float(y_val.mean()), 6),
        "feature_count_raw": len(ALL_FEATURE_COLUMNS),
        "models": results,
    }

    _write_phase4_report(
        summary,
        report_dir / "phase4_baseline_report.md",
        report_dir / "phase4_baseline_report.json",
    )
    return summary


def _write_phase4_report(summary: dict[str, Any], md_path: Path, json_path: Path) -> None:
    json_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "# CartIQ Phase 4: Purchase Intent Baseline Benchmark Report",
        "",
        f"- **Generated (UTC)**: `{summary['generated_at_utc']}`",
        f"- **Gold Dataset**: `{summary['gold_parquet']}`",
        f"- **Evaluation Partition**: `{summary['evaluation_split']}` (`{summary['val_rows']:,}` snapshots; positive rate `{summary['val_positive_rate'] * 100:.2f}%`) — **`test` partition untouched**",
        f"- **Training Partition**: `train` (`{summary['train_rows']:,}` snapshots; positive rate `{summary['train_positive_rate'] * 100:.2f}%`)",
        "",
        "## 1. Validation Model Comparison",
        "",
        "| Model | ROC-AUC | PR-AUC | Log Loss | Brier | F1 @ 0.50 | Precision @ 0.50 | Recall @ 0.50 | Coveo W-Micro-F1 @ 0.50 | Best Coveo W-Micro-F1 (Threshold) | Train (s) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in summary["models"]:
        vm = m["validation_metrics"]
        at50 = vm["at_0_50"]
        best_c = vm["best_by_coveo_weighted_micro_f1"]
        lines.append(
            f"| `{m['model_name']}` | {vm['roc_auc']:.4f} | {vm['pr_auc']:.4f} | {vm['log_loss']:.4f} | "
            f"{vm['brier_score']:.4f} | {at50['f1']:.4f} | {at50['precision']:.4f} | {at50['recall']:.4f} | "
            f"{at50['coveo_weighted_micro_f1']:.4f} | {best_c['coveo_weighted_micro_f1']:.4f} ({best_c['threshold']:.2f}) | {m['train_seconds']:.2f} |"
        )

    lines.extend(
        [
            "",
            "## 2. Business Capacity & Per-Checkpoint Accuracy (at Threshold 0.50)",
            "",
            "| Model | Top 5% Prec | Top 10% Prec | Top 20% Prec | T0 Acc | T2 Acc | T4 Acc | T6 Acc | T8 Acc | T10 Acc |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for m in summary["models"]:
        vm = m["validation_metrics"]
        cap = vm["capacity_precision"]
        cp_acc = vm["at_0_50"]["checkpoint_accuracy"]
        cp_vals = " | ".join(f"{cp_acc.get(str(k), 0.0):.4f}" for k in (0, 2, 4, 6, 8, 10))
        lines.append(
            f"| `{m['model_name']}` | {cap['top_5pct']:.4f} | {cap['top_10pct']:.4f} | {cap['top_20pct']:.4f} | {cp_vals} |"
        )

    lines.extend(["", "## 3. Threshold Sensitivity (Class-Imbalance Investigation)", ""])
    for m in summary["models"]:
        if m["model_name"] == "dummy_most_frequent":
            continue
        lines.append(f"### `{m['model_name']}`")
        lines.append("| Threshold | Accuracy | Precision | Recall | F1 | Coveo W-Micro-F1 | TN | FP | FN | TP |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for tr in m["validation_metrics"]["threshold_sweep"]:
            cm = tr["confusion_matrix"]
            lines.append(
                f"| {tr['threshold']:.2f} | {tr['accuracy']:.4f} | {tr['precision']:.4f} | "
                f"{tr['recall']:.4f} | {tr['f1']:.4f} | {tr['coveo_weighted_micro_f1']:.4f} | "
                f"{cm['tn']:,} | {cm['fp']:,} | {cm['fn']:,} | {cm['tp']:,} |"
            )
        lines.append("")

    lines.extend(["## 4. Initial Feature Importance Signals", ""])
    for m in summary["models"]:
        if not m["top_features"]:
            continue
        lines.append(f"### `{m['model_name']}` (Top {len(m['top_features'])})")
        if "signed_coef" in m["top_features"][0]:
            lines.append("| Feature | |Coef| | Signed Coef |")
            lines.append("| :--- | ---: | ---: |")
            for tf in m["top_features"]:
                lines.append(f"| `{tf['feature']}` | {tf['importance']:.4f} | {tf['signed_coef']:+.4f} |")
        else:
            lines.append("| Feature | Impurity Importance |")
            lines.append("| :--- | ---: |")
            for tf in m["top_features"]:
                lines.append(f"| `{tf['feature']}` | {tf['importance']:.4f} |")
        lines.append("")

    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="CartIQ Phase 4 Baseline Model Training")
    project_root = Path(__file__).resolve().parents[3]
    parser.add_argument(
        "--gold-parquet",
        type=Path,
        default=project_root / "data" / "gold" / "full" / "fact_cart_prediction.parquet",
    )
    parser.add_argument("--model-dir", type=Path, default=project_root / "models" / "baselines")
    parser.add_argument("--report-dir", type=Path, default=project_root / "reports")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train_and_benchmark_baselines(
        gold_parquet=args.gold_parquet,
        model_dir=args.model_dir,
        report_dir=args.report_dir,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()

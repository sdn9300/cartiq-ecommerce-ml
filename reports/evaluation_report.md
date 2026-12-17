# CartIQ Final Evaluation Report (Holdout `test` Partition)

- **Generated (UTC)**: `2026-12-06T07:19:28.212119+00:00`
- **Purchase Intent Holdout (`test`)**: `130,531` snapshots across `32,247` sessions (positive rate `21.38%`)
- **Recommendation Holdout (`test`)**: `394,056` session prefixes (`153,478` cold-start; `7,632` cold-start with search)
- **Adversarial Validation (`train` vs `test`, 3-fold CV ROC-AUC)**: `0.53637` ± `0.00137` (confirms zero distribution shift across session-hash split)

## 1. Problem A — Purchase Intent Holdout Results (`test`)

Thresholds locked from Phase 5 `val`: Benchmark = `0.50`, Operational F1 = `0.25`.

| Model | ROC-AUC | PR-AUC | Log Loss | Brier | ECE | Top-5% Prec | Coveo W-Micro-F1 (0.50) | Operational F1 (0.25) | Artifact (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lgbm_selected_calibrated` | 0.7045 | 0.3930 | 0.4736 | 0.1525 | 0.0057 | 0.5251 | 3.5523 | 0.4400 | 26.56 |
| `dummy_most_frequent` | 0.5000 | 0.2138 | 3.4465 | 0.2138 | 0.2138 | 0.2088 | 3.5362 | 0.0000 | 0.01 |
| `logistic_regression` | 0.6598 | 0.3273 | 0.4942 | 0.1598 | 0.0120 | 0.4146 | 3.5258 | 0.3964 | 0.01 |
| `decision_tree` | 0.6591 | 0.3381 | 0.4919 | 0.1587 | 0.0088 | 0.4428 | 3.5406 | 0.4069 | 0.04 |
| `random_forest` | 0.6909 | 0.3774 | 0.4810 | 0.1550 | 0.0168 | 0.5056 | 3.5449 | 0.4235 | 20.38 |

### Selected Model Session-Level 95% Bootstrap CIs (`test`)

| Metric | Mean | 95% CI Low | 95% CI High |
| :--- | ---: | ---: | ---: |
| `roc_auc` | 0.70445 | 0.69844 | 0.71113 |
| `pr_auc` | 0.39290 | 0.38269 | 0.40534 |
| `log_loss` | 0.47335 | 0.46636 | 0.48059 |
| `brier_score` | 0.15238 | 0.14936 | 0.15527 |
| `coveo_weighted_micro_f1` | 3.55354 | 3.53046 | 3.57952 |
| `operational_f1` | 0.43964 | 0.43202 | 0.44861 |

### Sensitivity Target Check (`session_purchase_target` vs `sku_purchase_target` on `test`)
- Primary (`sku_purchase_target`): ROC-AUC `0.7045`, PR-AUC `0.3930`
- Sensitivity (`session_purchase_target`): ROC-AUC `0.6906`, PR-AUC `0.3972`

### Purchase Intent Feature Ablation Study (`val`, LightGBM 220 trees)

| Feature Group | Raw Features | ROC-AUC | PR-AUC | Log Loss | Coveo W-Micro-F1 (0.50) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `session_only` | 11 | 0.6581 | 0.3436 | 0.4961 | 3.5270 |
| `product_only` | 9 | 0.6231 | 0.2918 | 0.5079 | 3.5209 |
| `search_only` | 8 | 0.5315 | 0.2410 | 0.5215 | 3.5174 |
| `session_plus_product` | 20 | 0.6823 | 0.3637 | 0.4874 | 3.5294 |
| `session_plus_product_plus_search` | 27 | 0.6829 | 0.3654 | 0.4872 | 3.5260 |
| `full_with_temporal_and_interaction` | 37 | 0.7047 | 0.3960 | 0.4774 | 3.5391 |

## 2. Problem B — Session-Based Recommendation Holdout Results (`test`)

| Model | MRR@20 | F1@20 | NDCG@20 | Recall@10 | Coverage@20 | Top-10 Conc. | Warm MRR@20 | Cold-Start+Search MRR@20 | Artifact (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity_weighted` | 0.00988 | 0.00530 | 0.01730 | 0.0224 | 0.0003 | 0.5000 | 0.01231 | 0.00210 | 3.63 |
| `item_cf_transition_hybrid` | 0.16482 | 0.04999 | 0.20219 | 0.2580 | 0.7147 | 0.2091 | 0.26610 | 0.00210 | 24.00 |
| `hybrid_full_tuned` | 0.16530 | 0.05035 | 0.20323 | 0.2599 | 0.7167 | 0.1981 | 0.26612 | 0.02618 | 61.38 |

### Hybrid Recommender 95% Bootstrap CIs (`test`)

| Metric | Mean | 95% CI Low | 95% CI High |
| :--- | ---: | ---: | ---: |
| `mrr_at_20` | 0.16528 | 0.16440 | 0.16619 |
| `f1_at_20` | 0.05036 | 0.05014 | 0.05061 |
| `ndcg_at_20` | 0.20321 | 0.20222 | 0.20427 |

## 3. Engineering & Latency Benchmarks
- **Purchase Intent (`lgbm_selected_calibrated`)**: Single-row median `11.81 ms` (p95 `15.88 ms`, p99 `18.75 ms`); batch throughput **`12,576.1` rows/sec**.
- **Hybrid Recommender (`hybrid_full_tuned`)**: Single-session median `1.94 ms` (p95 `6.19 ms`, p99 `8.69 ms`); batch throughput **`15,678.4` sessions/sec**.

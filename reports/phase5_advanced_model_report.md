# CartIQ Phase 5: Advanced Purchase Prediction Report (LightGBM, Calibration, SHAP & Error Analysis)

- **Generated (UTC)**: `2026-12-06T05:13:02.599185+00:00`
- **Evaluation Split**: `val` (`130,544` snapshots) — **`test` partition untouched**
- **Selected Model**: `lgbm_high_cap_127_sigmoid` (`purchase_intent_v1.0.0`)

## 1. Hyperparameter & Class-Weight Candidate Comparison (`val`)

| Candidate | Best Iter | ROC-AUC | PR-AUC | Log Loss | Brier | ECE | Top 5% Prec | Best Coveo W-Micro-F1 (Thresh) | Best F1 (Thresh) | Train (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `lgbm_shallow_reg` | 284 | 0.7058 | 0.3980 | 0.4768 | 0.1538 | 0.0033 | 0.5277 | 3.5403 (0.50) | 0.4458 (0.25) | 58.90 |
| `lgbm_medium_63` | 365 | 0.7064 | 0.3986 | 0.4765 | 0.1538 | 0.0040 | 0.5312 | 3.5396 (0.55) | 0.4465 (0.20) | 86.40 |
| `lgbm_high_cap_127` | 315 | 0.7069 | 0.4000 | 0.4763 | 0.1536 | 0.0040 | 0.5293 | 3.5402 (0.55) | 0.4477 (0.20) | 124.25 |
| `lgbm_balanced_63` | 4 | 0.6752 | 0.3546 | 0.5175 | 0.1677 | 0.0463 | 0.4696 | 3.5271 (0.30) | 0.4152 (0.25) | 19.07 |

## 2. Probability Calibration Comparison (`val`, fitted on `train` only)

| Variant | ROC-AUC | PR-AUC | Log Loss | Brier Score | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `lgbm_high_cap_127_uncalibrated` | 0.7069 | 0.4000 | 0.4763 | 0.1536 | 0.0040 |
| `lgbm_high_cap_127_sigmoid` | 0.7072 | 0.4000 | 0.4762 | 0.1536 | 0.0039 |
| `lgbm_high_cap_127_isotonic` | 0.7071 | 0.3999 | 0.4762 | 0.1536 | 0.0037 |

## 3. Selected Model Performance Across Checkpoints (`lgbm_high_cap_127_sigmoid`)
- **Benchmark Threshold (`Coveo W-Micro-F1`)**: `0.50` -> **3.5400** (Accuracy `0.7868`)
- **Operational Threshold (`F1`)**: `0.25` -> **F1 `0.4468`** (Precision `0.3655`, Recall `0.5746`)

| Checkpoint | Snapshots | Positive Rate | Accuracy @ Operational Thresh | Accuracy @ Benchmark Thresh |
| :--- | ---: | ---: | ---: | ---: |
| `T0` | 32,252 | 20.42% | 0.6979 | 0.7942 |
| `T2` | 26,892 | 22.70% | 0.6695 | 0.7770 |
| `T4` | 21,850 | 21.48% | 0.6908 | 0.7873 |
| `T6` | 18,796 | 22.02% | 0.6945 | 0.7864 |
| `T8` | 16,393 | 22.16% | 0.7002 | 0.7864 |
| `T10` | 14,361 | 22.18% | 0.7018 | 0.7887 |

## 4. SHAP Global Feature Importance (TreeSHAP)

| Rank | Feature | Mean |SHAP| | Mean SHAP (Purchase Y=1) | Mean SHAP (Abandon Y=0) |
| ---: | :--- | ---: | ---: | ---: |
| 1 | `target_product_price_bucket` | 0.2009 | +0.0509 | -0.0176 |
| 2 | `unique_products_viewed` | 0.1840 | +0.0472 | -0.0318 |
| 3 | `time_since_last_product_ms` | 0.1520 | +0.0641 | -0.0065 |
| 4 | `non_paired_event_count` | 0.1496 | +0.0250 | +0.0008 |
| 5 | `time_since_prev_target_interaction_ms` | 0.1486 | +0.0522 | -0.0074 |
| 6 | `events_after_first_add` | 0.1277 | +0.0254 | +0.0073 |
| 7 | `target_product_interest_ratio` | 0.1133 | +0.0277 | -0.0033 |
| 8 | `time_between_cart_events_ms` | 0.0801 | +0.0095 | -0.0141 |
| 9 | `time_to_first_add_ms` | 0.0785 | +0.0245 | +0.0158 |
| 10 | `target_product_category_l1_06fa312761d4b39e2f649781514ac69a4c1505c221fc463426d38a2de1679683` | 0.0733 | +0.0027 | -0.0034 |
| 11 | `pageview_count` | 0.0645 | -0.0007 | -0.0100 |
| 12 | `target_views_per_session_event` | 0.0597 | +0.0216 | +0.0105 |
| 13 | `product_detail_count` | 0.0528 | +0.0026 | -0.0149 |
| 14 | `target_product_category_l1_0665a81d19c89281cc00e7f7d779ded2ed42c933838602c303f2364d8e6b7059` | 0.0524 | +0.0074 | -0.0021 |
| 15 | `time_since_first_add_ms` | 0.0509 | -0.0094 | -0.0282 |

### Checkpoint Driver Shift (`T0` vs `T10` Top SHAP Features)

- **T0**: `events_after_first_add` (0.2140), `target_product_price_bucket` (0.2004), `non_paired_event_count` (0.1750), `unique_products_viewed` (0.1725), `time_since_prev_target_interaction_ms` (0.1571)
- **T10**: `unique_products_viewed` (0.1975), `target_product_price_bucket` (0.1915), `events_after_first_add` (0.1593), `time_since_last_product_ms` (0.1530), `non_paired_event_count` (0.1396)

## 5. Error Analysis Slices (at Operational Threshold)

| Slice | Count | Actual Pos Rate | Mean Pred Prob | Accuracy | FP Rate | FN Rate |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `by_metadata_presence: has_metadata` | 130,544 | 21.71% | 0.2201 | 0.6911 | 0.2166 | 0.0923 |
| `by_search_presence: has_search` | 31,114 | 25.63% | 0.2643 | 0.6098 | 0.3125 | 0.0777 |
| `by_search_presence: no_search` | 99,430 | 20.48% | 0.2063 | 0.7165 | 0.1865 | 0.0969 |
| `by_target_removed_after_add: removed_after_add` | 35 | 25.71% | 0.3842 | 0.2000 | 0.7143 | 0.0857 |
| `by_target_removed_after_add: not_removed_after_add` | 130,509 | 21.71% | 0.2201 | 0.6912 | 0.2164 | 0.0923 |
| `by_price_bucket_band: low_1_to_3` | 16,558 | 13.75% | 0.1425 | 0.8256 | 0.0617 | 0.1127 |
| `by_price_bucket_band: mid_4_to_7` | 52,605 | 22.07% | 0.2237 | 0.6790 | 0.2276 | 0.0934 |
| `by_price_bucket_band: high_8_to_10` | 61,317 | 23.55% | 0.2379 | 0.6655 | 0.2486 | 0.0859 |
| `by_price_bucket_band: missing_price` | 64 | 21.88% | 0.2978 | 0.3750 | 0.5312 | 0.0938 |

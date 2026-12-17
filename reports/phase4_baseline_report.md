# CartIQ Phase 4: Purchase Intent Baseline Benchmark Report

- **Generated (UTC)**: `2026-12-06T04:26:22.316703+00:00`
- **Gold Dataset**: `C:/My Projects/Data Science & Data Analytics Projects/Portfolio Project/Cart IQ ML E-Commerce Project/data/gold/full/fact_cart_prediction.parquet`
- **Evaluation Partition**: `val` (`130,544` snapshots; positive rate `21.71%`) — **`test` partition untouched**
- **Training Partition**: `train` (`610,218` snapshots; positive rate `21.97%`)

## 1. Validation Model Comparison

| Model | ROC-AUC | PR-AUC | Log Loss | Brier | F1 @ 0.50 | Precision @ 0.50 | Recall @ 0.50 | Coveo W-Micro-F1 @ 0.50 | Best Coveo W-Micro-F1 (Threshold) | Train (s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_most_frequent` | 0.5000 | 0.2171 | 3.4990 | 0.2171 | 0.0000 | 0.0000 | 0.0000 | 3.5217 | 3.5217 (0.30) | 7.28 |
| `logistic_regression` | 0.6553 | 0.3247 | 0.4997 | 0.1621 | 0.0336 | 0.3705 | 0.0176 | 3.5095 | 3.5195 (0.70) | 21.45 |
| `logistic_regression_balanced` | 0.6566 | 0.3254 | 0.6572 | 0.2316 | 0.4107 | 0.3109 | 0.6049 | 2.8010 | 3.4776 (0.70) | 20.48 |
| `decision_tree` | 0.6636 | 0.3472 | 0.4939 | 0.1596 | 0.0830 | 0.5478 | 0.0449 | 3.5298 | 3.5307 (0.60) | 32.08 |
| `random_forest` | 0.6913 | 0.3832 | 0.4846 | 0.1565 | 0.0380 | 0.6268 | 0.0196 | 3.5298 | 3.5298 (0.50) | 137.95 |

## 2. Business Capacity & Per-Checkpoint Accuracy (at Threshold 0.50)

| Model | Top 5% Prec | Top 10% Prec | Top 20% Prec | T0 Acc | T2 Acc | T4 Acc | T6 Acc | T8 Acc | T10 Acc |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_most_frequent` | 0.2205 | 0.2310 | 0.2165 | 0.7958 | 0.7730 | 0.7852 | 0.7798 | 0.7784 | 0.7782 |
| `logistic_regression` | 0.4042 | 0.3894 | 0.3598 | 0.7942 | 0.7707 | 0.7821 | 0.7766 | 0.7750 | 0.7749 |
| `logistic_regression_balanced` | 0.4048 | 0.3925 | 0.3619 | 0.6508 | 0.5970 | 0.5975 | 0.6156 | 0.6312 | 0.6506 |
| `decision_tree` | 0.4587 | 0.4244 | 0.3741 | 0.7954 | 0.7726 | 0.7848 | 0.7826 | 0.7849 | 0.7849 |
| `random_forest` | 0.5146 | 0.4615 | 0.4064 | 0.7958 | 0.7736 | 0.7853 | 0.7831 | 0.7831 | 0.7829 |

## 3. Threshold Sensitivity (Class-Imbalance Investigation)

### `logistic_regression`
| Threshold | Accuracy | Precision | Recall | F1 | Coveo W-Micro-F1 | TN | FP | FN | TP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.7336 | 0.3662 | 0.3111 | 0.3364 | 3.2983 | 86,950 | 15,255 | 19,524 | 8,815 |
| 0.40 | 0.7748 | 0.4015 | 0.0764 | 0.1283 | 3.4845 | 98,979 | 3,226 | 26,175 | 2,164 |
| 0.50 | 0.7802 | 0.3705 | 0.0176 | 0.0336 | 3.5095 | 101,359 | 846 | 27,841 | 498 |
| 0.60 | 0.7820 | 0.3288 | 0.0043 | 0.0084 | 3.5173 | 101,958 | 247 | 28,218 | 121 |
| 0.70 | 0.7824 | 0.2288 | 0.0010 | 0.0019 | 3.5195 | 102,114 | 91 | 28,312 | 27 |

### `logistic_regression_balanced`
| Threshold | Accuracy | Precision | Recall | F1 | Coveo W-Micro-F1 | TN | FP | FN | TP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.2818 | 0.2283 | 0.9694 | 0.3695 | 1.2727 | 9,317 | 92,888 | 866 | 27,473 |
| 0.40 | 0.4532 | 0.2616 | 0.8333 | 0.3982 | 2.0367 | 35,552 | 66,653 | 4,725 | 23,614 |
| 0.50 | 0.6232 | 0.3109 | 0.6049 | 0.4107 | 2.8010 | 64,219 | 37,986 | 11,197 | 17,142 |
| 0.60 | 0.7303 | 0.3641 | 0.3246 | 0.3432 | 3.2832 | 86,138 | 16,067 | 19,141 | 9,198 |
| 0.70 | 0.7733 | 0.4045 | 0.0941 | 0.1527 | 3.4776 | 98,278 | 3,927 | 25,672 | 2,667 |

### `decision_tree`
| Threshold | Accuracy | Precision | Recall | F1 | Coveo W-Micro-F1 | TN | FP | FN | TP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.7163 | 0.3640 | 0.4108 | 0.3860 | 3.2185 | 81,866 | 20,339 | 16,697 | 11,642 |
| 0.40 | 0.7735 | 0.4396 | 0.1587 | 0.2332 | 3.4772 | 96,474 | 5,731 | 23,843 | 4,496 |
| 0.50 | 0.7846 | 0.5478 | 0.0449 | 0.0830 | 3.5298 | 101,154 | 1,051 | 27,066 | 1,273 |
| 0.60 | 0.7848 | 0.6509 | 0.0189 | 0.0367 | 3.5307 | 101,918 | 287 | 27,804 | 535 |
| 0.70 | 0.7838 | 0.6977 | 0.0074 | 0.0147 | 3.5260 | 102,114 | 91 | 28,129 | 210 |

### `random_forest`
| Threshold | Accuracy | Precision | Recall | F1 | Coveo W-Micro-F1 | TN | FP | FN | TP |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0.7424 | 0.4026 | 0.3857 | 0.3940 | 3.3370 | 85,984 | 16,221 | 17,408 | 10,931 |
| 0.40 | 0.7843 | 0.5139 | 0.1192 | 0.1936 | 3.5284 | 99,009 | 3,196 | 24,960 | 3,379 |
| 0.50 | 0.7846 | 0.6268 | 0.0196 | 0.0380 | 3.5298 | 101,874 | 331 | 27,783 | 556 |
| 0.60 | 0.7836 | 0.7246 | 0.0053 | 0.0105 | 3.5251 | 102,148 | 57 | 28,189 | 150 |
| 0.70 | 0.7829 | 0.5833 | 0.0002 | 0.0005 | 3.5218 | 102,200 | 5 | 28,332 | 7 |

## 4. Initial Feature Importance Signals

### `logistic_regression` (Top 12)
| Feature | |Coef| | Signed Coef |
| :--- | ---: | ---: |
| `non_paired_event_count` | 1.3634 | -1.3634 |
| `pageview_count` | 1.0036 | +1.0036 |
| `event_count` | 0.6887 | +0.6887 |
| `target_product_category_l1_0665a81d19c89281cc00e7f7d779ded2ed42c933838602c303f2364d8e6b7059` | 0.4882 | -0.4882 |
| `unique_products_viewed` | 0.4151 | -0.4151 |
| `target_views_per_session_event` | 0.3862 | -0.3862 |
| `target_product_interest_ratio` | 0.3044 | +0.3044 |
| `target_product_category_l1_f799512e75c65fd48a6f5623fa0546ce00e4d0e491079973f10d578a8d98c150` | 0.2380 | -0.2380 |
| `remove_count` | 0.1987 | +0.1987 |
| `target_product_category_l1_115a6a7017ee55752b8487c77dfde92b0d501d10a2e69c420d5d535205b27f81` | 0.1971 | -0.1971 |
| `target_product_category_l1_f549918f716c59de0018c6252a3d95db8ddf857c02399cc29d72613cf565d0dc` | 0.1965 | -0.1965 |
| `target_product_category_l1_06fa312761d4b39e2f649781514ac69a4c1505c221fc463426d38a2de1679683` | 0.1228 | -0.1228 |

### `logistic_regression_balanced` (Top 12)
| Feature | |Coef| | Signed Coef |
| :--- | ---: | ---: |
| `non_paired_event_count` | 1.2851 | -1.2851 |
| `pageview_count` | 0.9729 | +0.9729 |
| `event_count` | 0.6671 | +0.6671 |
| `unique_products_viewed` | 0.4013 | -0.4013 |
| `target_views_per_session_event` | 0.3721 | -0.3721 |
| `target_product_interest_ratio` | 0.3104 | +0.3104 |
| `target_product_category_l1_0665a81d19c89281cc00e7f7d779ded2ed42c933838602c303f2364d8e6b7059` | 0.2803 | -0.2803 |
| `target_product_category_l1_1764afa1f05ee0c655c2a48d9115ec00168d1a594f7f63ff6daca25ff569a3c4` | 0.2777 | +0.2777 |
| `remove_count` | 0.2304 | +0.2304 |
| `time_since_last_product_ms` | 0.1455 | +0.1455 |
| `target_product_category_l1_f549918f716c59de0018c6252a3d95db8ddf857c02399cc29d72613cf565d0dc` | 0.1363 | -0.1363 |
| `events_after_first_add` | 0.1224 | -0.1224 |

### `decision_tree` (Top 12)
| Feature | Impurity Importance |
| :--- | ---: |
| `time_since_last_product_ms` | 0.1853 |
| `remove_count` | 0.1605 |
| `target_product_price_bucket` | 0.1089 |
| `unique_products_viewed` | 0.1021 |
| `time_since_prev_target_interaction_ms` | 0.0934 |
| `target_views_per_session_event` | 0.0754 |
| `time_since_first_add_ms` | 0.0514 |
| `target_product_views` | 0.0364 |
| `target_product_category_l1_0665a81d19c89281cc00e7f7d779ded2ed42c933838602c303f2364d8e6b7059` | 0.0263 |
| `non_paired_event_count` | 0.0256 |
| `time_to_first_add_ms` | 0.0234 |
| `target_product_interest_ratio` | 0.0196 |

### `random_forest` (Top 12)
| Feature | Impurity Importance |
| :--- | ---: |
| `time_since_last_product_ms` | 0.1016 |
| `time_since_prev_target_interaction_ms` | 0.0803 |
| `target_product_price_bucket` | 0.0729 |
| `remove_count` | 0.0596 |
| `unique_products_viewed` | 0.0584 |
| `time_since_first_add_ms` | 0.0516 |
| `target_product_interest_ratio` | 0.0488 |
| `time_to_first_add_ms` | 0.0481 |
| `elapsed_session_time_ms` | 0.0448 |
| `target_views_per_session_event` | 0.0432 |
| `product_detail_count` | 0.0413 |
| `pageview_count` | 0.0370 |

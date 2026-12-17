# CartIQ Phase 3: Target Construction, Split Manifest & Leakage Audit Report

- **Generated (UTC)**: `2026-12-06T04:00:23.825432+00:00`
- **Gold Dataset**: `data/gold/full/fact_cart_prediction.parquet`
- **Deterministic Split Seed**: `42` (70% train / 15% val / 15% test by `session_id_hash`)
- **Cross-Split Session Leakage Check**: `0` overlapping sessions (must be `0`)

## 1. Cart Session Filtering & Edge-Case Exclusions
- **Total candidate sessions with `add` event**: 214,684
- **Eligible sessions producing >= 1 checkpoint snapshot**: 214,585
- **Sessions with zero valid pre-purchase checkpoints (e.g., immediate purchase after first add)**: 0
- **Eligible sessions with > 1 `add` event (multi-add)**: 62,873
- **Total checkpoint snapshots generated**: 871,293

| Exclusion Reason | Excluded Sessions |
| :--- | ---: |
| `purchase_before_first_add` | 99 |

## 2. Target Label Distribution (Primary SKU-Specific vs. Sensitivity Session-Level)
- **Primary (`sku_purchase_target == 1`)**: 43,964 / 214,585 sessions (**20.49%**)
- **Sensitivity (`session_purchase_target == 1`)**: 46,039 / 214,585 sessions (**21.45%**)

| Checkpoint (`nb_after_add`) | Snapshots | `sku_purchase_target` Positives (%) | `session_purchase_target` Positives (%) |
| ---: | ---: | ---: | ---: |
| `T0` | 214,585 | 43,964 (20.49%) | 46,039 (21.45%) |
| `T2` | 179,336 | 40,888 (22.8%) | 42,963 (23.96%) |
| `T4` | 146,317 | 31,721 (21.68%) | 33,796 (23.1%) |
| `T6` | 125,568 | 27,854 (22.18%) | 29,925 (23.83%) |
| `T8` | 109,510 | 24,506 (22.38%) | 26,567 (24.26%) |
| `T10` | 95,977 | 21,406 (22.3%) | 23,431 (24.41%) |

## 3. Session-Level Train / Validation / Test Partition
| Split | Sessions | Checkpoint Snapshots |
| :--- | ---: | ---: |
| `train` | 150,086 | 610,218 |
| `val` | 32,252 | 130,544 |
| `test` | 32,247 | 130,531 |

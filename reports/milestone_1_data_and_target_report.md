# CartIQ Milestone 1 Report: Blueprint Verification, Sample Data Audit & Target Construction

**Date:** 2026-12-05  
**Scope:** Phase 0 (Project Initialization & Governance) + Phase 1 (Sample Data Understanding & Target Contract Verification)

---

## 1. Blueprint Legitimacy & Accuracy Audit

Before writing modeling or pipeline code, every technical and methodological claim in the CartIQ Blueprint (v1.0) was cross-checked against Coveo's official `SIGIR-ecom-data-challenge` repository (`README.md`, `README_DC_2021.md`, `Terms & Conditions.txt`, `start/dataset_stats.py`, `evaluation/evaluation.py`, and `submission/cart_example.py`) and the three downloaded sample CSVs.

### Verified Accurate
- **Problem Formulation & Checkpoints**: The official cart-abandonment task evaluates predictions at `nb_after_add` in `{0, 2, 4, 6, 8, 10}` events after the first add-to-cart, with weights `{0: 1.0, 2: 0.9, 4: 0.8, 6: 0.7, 8: 0.6, 10: 0.5}`.
- **Metric Equivalence**: In `evaluation/evaluation.py`, per-checkpoint `micro_f1` is computed as `num_correct / len(p_and_l)` (binary accuracy).
- **Recommendation Metrics**: `MRR@20` (next-item, `mrr_at_k`) and `F1@20` (subsequent-items, `f1_at_k`) match `evaluation.py`.
- **Anonymization & Data Restrictions**: `Terms & Conditions.txt` enforces non-commercial research/educational use only, prohibits redistribution (Section 5), and prohibits reverse-engineering/de-anonymization (Section 2).
- **Data Quirks**: Non-chronological file ordering, paired PDP `detail` + `pageview` events, consecutive `remove` events, 30-minute session boundaries, and week-shifted timestamps are all explicitly confirmed in `README_DC_2021.md`.

### Critical Implementation Nuances Uncovered During Verification
1. **`weighted_micro_f1` Is an Unnormalized Weighted Sum (Max = `4.5`), Not a Weighted Average**:  
   In `evaluation/evaluation.py` (`weighted_micro_f1`), the score is `sum(f1 * weights[n])` without dividing by `sum(weights) = 4.5`. That explains why official leaderboard scores are ~`3.58–3.63`. Our `src/evaluation/coveo_metrics.py` reproduces this exact behavior.
2. **SKU-Specific vs. Session-Level Purchase Target Divergence**:  
   `README_DC_2021.md` states *"predict whether the shopper will buy X or not in that session"*, whereas `submission/cart_example.py` labels any session with a `purchase` after `add` as `1` regardless of SKU, and `README_DC_2021.md` specifies cutting test sessions before the first `purchase` event. Our `src/features/target_construction.py` explicitly computes both `sku_purchase_target` (primary) and `session_purchase_target` (sensitivity) without conflating them.
3. **Actual CSV Serialization Formats Differ Slightly from Docs**:
   - `browsing_train_sample.csv` uses `event_type = "event_product"` (not `"event"`).
   - `search_train_sample.csv` encodes `product_skus_hash` as single-quoted Python list literals (`['...', '...']`), so `ast.literal_eval` is required rather than `json.loads`.
   - `sku_to_content_sample.csv` stores `price_bucket` as float strings (`"7.0"`, `"2.0"`) and has 50% completely null metadata rows (2 of 4 SKUs).
   - Dense vectors (`query_vector`, `description_vector`, `image_vector`) are all **50-dimensional** JSON float arrays.
4. **Sample CSV Scope Limitation**:  
   `browsing_train_sample.csv` has 34 events across 2 sessions (`detail` and `pageview` only — **0 `add`, `purchase`, or `remove` events**) and 0 session/SKU overlap with `search_train_sample.csv` and `sku_to_content_sample.csv`. Full pipeline execution and model training require the complete Coveo archive.
5. **Python Environment Check**:  
   The active environment is Python `3.14.2` with `numpy`, `pandas`, `pyarrow`, `scipy`, `scikit-learn`, `pydantic`, `plotly`, `streamlit`, `pytest`, `langgraph`, and `groq` installed. Phase 2+ packages (`polars`, `duckdb`, `lightgbm`, `shap`, `mlflow`, `fastapi`) should be installed in a dedicated project virtual environment after confirming wheel availability.

---

## 2. Empirical Sample Audit Results (`data/raw/sample/`)

Verified via `scripts/coveo_dataset_stats.py` and `python -m src.data.sample_audit`:
- **`browsing_train_sample.csv`** (6,117 bytes, 34 rows): 2 distinct sessions, 6 distinct SKUs, 10 `event_product` (`detail`) events, 24 `pageview` events, 0 exact duplicate rows, **9 timestamp ties** (5 in session 1, 4 in session 2) caused by paired PDP `detail` + `pageview` events at identical millisecond timestamps.
- **`search_train_sample.csv`** (18,350 bytes, 10 rows): 7 distinct sessions, 10/10 valid 50-dim `query_vector`s, 3/10 empty `product_skus_hash` (7 rows contain 3–25 SKUs), 10/10 empty `clicked_skus_hash`.
- **`sku_to_content_sample.csv`** (4,908 bytes, 4 rows): 4 distinct SKUs; 2 complete rows (`price_bucket` `7.0` and `2.0`, 3-level `category_hash`, 50-dim `description_vector` and `image_vector`), 2 rows with all metadata columns empty.

---

## 3. Target Construction & Leakage-Prevention Contract

Implemented and unit-tested in `src/features/target_construction.py` and `tests/test_target_construction.py`:
1. **Chronological Reconstruction**: Sort per session by `(server_timestamp_epoch_ms, source_record_number)` and flag timestamp ties.
2. **Anchor Selection**: First event with `product_action == "add"` and non-empty `product_sku_hash`.
3. **Ambiguity Exclusions**: Exclude sessions with no `add`, missing target SKU on first `add`, a `purchase` strictly preceding first `add`, or a `purchase` sharing the exact millisecond timestamp of first `add`.
4. **Right-Censoring / Cut-Before-Purchase**: Checkpoints `k` in `(0, 2, 4, 6, 8, 10)` are only generated if `first_add_idx + k < first_purchase_idx`.
5. **Point-in-Time Causality**: Features at checkpoint `k` depend solely on `ordered[:first_add_idx + k + 1]`, verified by an automated counterfactual mutation test (`test_point_in_time_features_have_no_future_leakage`).

---

## 4. Next Gate to Proceed to Phase 2
1. Request and download the full Coveo SIGIR eCommerce 2021 archive (`browsing_train.csv`, `search_train.csv`, `sku_to_content.csv`) into `data/raw/full/` (git-ignored).
2. Create an isolated `.venv` and install `duckdb`, `polars`, `lightgbm`, `shap`, `mlflow`, and `fastapi`.
3. Run Bronze manifest generation and Phase 2 Silver Parquet ETL on the full dataset.

# CartIQ — E-Commerce Conversion Intelligence & Session-Based Personalization Engine

**CartIQ** is an end-to-end applied machine-learning platform built on the **Coveo SIGIR eCommerce Data Challenge 2021** dataset (`36.08M` browsing events, `4.93M` sessions, `819.5K` search queries, `66,386` catalog SKUs). It solves two production e-commerce ML problems with strict temporal causality, calibrated probabilities, TreeSHAP explainability, FastAPI serving, interactive Streamlit analytics, MLflow tracking, and a LangGraph AI Analytics Copilot.

---

## System Architecture

```mermaid
flowchart LR
    Raw["Bronze CSVs (Coveo SIGIR 2021)"] --> Silver["Silver Parquet ETL (Polars + DuckDB)"]
    Silver --> GoldPI["Gold Cart Snapshots (37 causal features, T0-T10)"]
    Silver --> GoldRec["Gold Session Prefixes (395K val / 394K test)"]
    GoldPI --> LGBM["Platt-Calibrated LightGBM + TreeSHAP (v1.0.0)"]
    GoldRec --> Hybrid["Hybrid Recommender: 0.92 CF + 0.05 Content + 0.03 Search (v1.0.0)"]
    LGBM --> API["FastAPI Inference Service (:8000)"]
    Hybrid --> API
    API --> UI["Streamlit 5-Page Dashboard (:8501)"]
    GoldPI --> Agent["LangGraph AI Copilot (DuckDB Read-Only SQL + Tools)"]
    API --> Agent
    Agent --> UI
    API --> Mon["MLflow (mlruns/) + PSI Feature Drift + JSONL Telemetry"]
```

---

## Key Holdout Results (`test` Split — Untouched Until Final Evaluation)

- **Adversarial Validation (`train` vs `test`, `n = 50,000` vs `50,000`)**: `0.53637 ± 0.00137` ROC-AUC. This indicates weak separability for the sampled deterministic session-hash partitions; it does not establish that temporal distribution shift is absent.

### Problem A — Cart Purchase Intent Prediction (`130,531` snapshots across `32,247` test sessions, pos. rate `21.38%`)

| Model | ROC-AUC | PR-AUC | ECE | Coveo W-Micro-F1 (`0.50`) | Operational F1 (`0.25`) | Single-Row Median |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `lgbm_selected_calibrated` | **0.7045** | **0.3930** | **0.0057** | **3.5523** | **0.4400** | `11.81 ms` |
| `random_forest` | 0.6909 | 0.3774 | 0.0168 | 3.5449 | 0.4235 | — |
| `decision_tree` | 0.6591 | 0.3381 | 0.0088 | 3.5406 | 0.4069 | — |
| `logistic_regression` | 0.6598 | 0.3273 | 0.0120 | 3.5258 | 0.3964 | — |
| `dummy_most_frequent` | 0.5000 | 0.2138 | 0.2138 | 3.5362 | 0.0000 | — |

- **Session-Level 95% Bootstrap CIs (`lgbm_selected_calibrated`)**: ROC-AUC `[0.69844, 0.71113]`, PR-AUC `[0.38269, 0.40534]`, Operational F1 `[0.43202, 0.44861]`.
- **Batch Throughput**: `12,576.1 rows/sec`.

### Problem B — Session-Based Next-Item Recommendation (`394,056` holdout prefixes; `153,478` cold-start; `7,632` cold-start with search)

| Model | MRR@20 | NDCG@20 | Recall@10 | Coverage@20 | Warm MRR@20 | Cold-Start+Search MRR@20 | Single-Session Median |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hybrid_full_tuned` | **0.16530** | **0.20323** | **0.2599** | **71.67%** | **0.26612** | **0.02618** | `1.94 ms` |
| `item_cf_transition_hybrid` | 0.16482 | 0.20219 | 0.2580 | 71.47% | 0.26610 | 0.00210 | — |
| `popularity_weighted` | 0.00988 | 0.01730 | 0.0224 | 0.03% | 0.01231 | 0.00210 | — |

- **Batch Throughput**: `15,678.4 sessions/sec`.

---

## Project Structure

```text
├── agent/                  # Phase 11 LangGraph StateGraph & read-only SQL/ML tools
├── api/                    # Phase 9 FastAPI backend, Pydantic v2 schemas & routes
├── app/                    # Phase 10-11 Streamlit 5-page executive UI & FT Plotly charts
├── configs/                # Centralized YAML configuration (default.yaml)
├── data/                   # Restricted Coveo CSV/Parquet medallion layers (git-ignored)
├── notebooks/              # Reproducible EDA, quality, evaluation & SHAP notebooks
├── reports/                # Evaluation reports, model card, data quality & JSON metrics
├── scripts/                # Official Coveo dataset stats helper
├── sql/                    # DuckDB SQL analytics templates
├── src/                    # Core ETL, feature engineering, models, inference, monitoring
│   ├── evaluation/         # Coveo metrics parity, calibration, bootstrap CIs & holdout eval
│   ├── features/           # Causal checkpoint slicing & recommendation prefix builders
│   ├── inference/          # Unified CartIQModelService (zero train-serving skew)
│   ├── models/             # Purchase intent (LightGBM/SHAP) & Hybrid Recommender
│   └── monitoring/         # JSONL telemetry, MLflow tracking & PSI drift detector
├── tests/                  # Automated unit, causality, API, MLOps & agent tests (42+)
├── Dockerfile
├── docker-compose.yml
└── requirements.txt
```

---

## Quickstart

### 1. Run Locally (FastAPI + Streamlit)

```bash
# Install dependencies
pip install -r requirements.txt

# Populate local MLflow tracking store from reports/
python -m src.monitoring.mlflow_tracker

# Start FastAPI Inference Service (Terminal 1)
uvicorn api.main:app --host 127.0.0.1 --port 8000

# Start Streamlit 5-Page Dashboard (Terminal 2)
streamlit run app/Home.py --server.port 8501
```

### 2. Run with Docker Compose

```bash
docker compose up --build
```

- FastAPI Swagger UI: `http://127.0.0.1:8000/docs`
- Streamlit App: `http://127.0.0.1:8501`
- Optional AI Copilot LLM key: set `GROQ_API_KEY` or `OPENAI_API_KEY` in environment (or enter an ephemeral session key in the **AI Analyst** page); otherwise CartIQ runs offline using the deterministic LangGraph tool router.

### 3. Run Training / Evaluation Pipelines & Test Suite

```bash
python -m src.data.silver_etl --raw-dir data/raw/full --silver-dir data/silver/full
python -m src.features.gold_cart_pipeline --silver-dir data/silver/full --gold-dir data/gold/full
python -m src.models.purchase_intent.train_baselines
python -m src.models.purchase_intent.train_advanced
python -m src.features.gold_rec_pipeline --silver-dir data/silver/full --gold-dir data/gold/full
python -m src.models.recommender.baselines
python -m src.models.recommender.advanced
python -m src.evaluation.holdout_eval

# Full automated verification
python -m pytest -v
```

---

## Dataset Governance & Restrictions

- **Source**: [Coveo SIGIR eCommerce Data Challenge 2021](https://www.coveo.com/en/ailabs/sigir-ecom-data-challenge) / [coveooss/SIGIR-ecom-data-challenge](https://github.com/coveooss/SIGIR-ecom-data-challenge)
- **Permitted Use**: Non-commercial research and educational purposes only.
- **Strict Controls**: Raw CSVs, processed Parquet layers, trained binaries, and MLflow artifacts are excluded via `.gitignore` and `.dockerignore`. Product displays render anonymized `product_sku_hash`, `category_hash`, and `price_bucket` (`1..10`) quantiles only — never fabricated product names or prices.

## Improvement and Implementation Plan

See [the improvement priorities and implementation plan](docs/IMPROVEMENT_AND_IMPLEMENTATION_PLAN.md) for prioritized fixes, problem statements, mission and architecture plans, phased delivery, evaluation gates, and edge-case coverage.

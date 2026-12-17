# CartIQ Phase 6: Session-Based Recommendation Baseline Report

- **Generated (UTC)**: `2026-12-06T06:10:21.256147+00:00`
- **Training Source**: `train` sessions (`2,295,463` sessions, `51,424` interacted SKUs; matrix build `72.82s`)
- **Evaluation Partition**: `val` (`395,662` examples, `153,924` cold-start prefixes, `24.42%` repeat-next-item rate) — **`test` untouched**

## 1. Validation Ranking & Coverage Comparison

| Model | MRR@20 | F1@20 | NDCG@20 | MAP@20 | Recall@5 | Recall@10 | Recall@20 | Coverage@20 | Top-10 Concentration | Warm MRR@20 | Cold-Start MRR@20 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `popularity_count` | 0.00923 | 0.00534 | 0.01674 | 0.00873 | 0.0129 | 0.0228 | 0.0385 | 0.0003 | 0.5000 | 0.01191 | 0.00503 |
| `popularity_weighted` | 0.00985 | 0.00526 | 0.01721 | 0.00949 | 0.0144 | 0.0224 | 0.0379 | 0.0003 | 0.5000 | 0.01222 | 0.00613 |
| `item_cf_cosine` | 0.14282 | 0.04771 | 0.18366 | 0.13623 | 0.1934 | 0.2427 | 0.2861 | 0.7244 | 0.2013 | 0.23055 | 0.00503 |
| `item_cf_weighted_recency` | 0.14748 | 0.04613 | 0.18273 | 0.13781 | 0.1914 | 0.2339 | 0.2762 | 0.7411 | 0.2006 | 0.23748 | 0.00613 |
| `item_cf_transition_hybrid` | 0.16488 | 0.05000 | 0.20212 | 0.15456 | 0.2125 | 0.2578 | 0.2999 | 0.7148 | 0.2090 | 0.26597 | 0.00613 |
| `item_cf_transition_hybrid_no_repeat` | 0.12262 | 0.03452 | 0.14466 | 0.10788 | 0.1442 | 0.1762 | 0.2102 | 0.7170 | 0.2085 | 0.19680 | 0.00613 |

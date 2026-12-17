# CartIQ Phase 7: Content-Based, Projected Search & Hybrid Recommendation Report

- **Generated (UTC)**: `2026-12-06T06:51:08.185165+00:00`
- **Unified Catalogue Vocabulary**: `66,386` SKUs (`31,950` with 50-dim `description_vector`, `28,370` with 50-dim `image_vector`)
- **Search Projection**: `50×50` Ridge projection fitted on `271,948` `train` search-click pairs (aligning `query_vector` into `description_vector` space)
- **Evaluation Partition**: `val` (`395,662` examples, `7,678` cold-start-with-search examples) — **`test` untouched**
- **Tuned Hybrid Weights**: `α=0.92` (Behaviour), `β=0.05` (Content), `γ=0.03` (Projected Search)

## 1. Ablation & Model Comparison (`val`)

| Model | MRR@20 | F1@20 | NDCG@20 | Recall@10 | Coverage@20 | Top-10 Conc. | Warm MRR@20 | Cold-Start+Search MRR@20 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `content_description_only` | 0.08072 | 0.02463 | 0.09829 | 0.1212 | 0.4604 | 0.1983 | 0.12821 | 0.00261 |
| `content_image_only` | 0.03397 | 0.01381 | 0.04831 | 0.0607 | 0.4159 | 0.2103 | 0.05169 | 0.00261 |
| `content_multimodal` | 0.07343 | 0.02744 | 0.09785 | 0.1250 | 0.4633 | 0.1992 | 0.11629 | 0.00261 |
| `search_projected_only` | 0.01060 | 0.00598 | 0.01919 | 0.0258 | 0.2218 | 0.4608 | 0.01271 | 0.02582 |
| `cf_behaviour_only` | 0.16488 | 0.05000 | 0.20212 | 0.2578 | 0.7146 | 0.2090 | 0.26597 | 0.00261 |
| `hybrid_no_image` | 0.16519 | 0.05011 | 0.20261 | 0.2591 | 0.7108 | 0.1975 | 0.26574 | 0.02582 |
| `hybrid_no_search` | 0.16479 | 0.05006 | 0.20213 | 0.2582 | 0.7050 | 0.2073 | 0.26582 | 0.00261 |
| `hybrid_full_tuned` | 0.16530 | 0.05032 | 0.20306 | 0.2596 | 0.7153 | 0.1979 | 0.26591 | 0.02582 |

## 2. Hybrid Weight Grid Tuning (`val` Tuning Slice)

| α (Behaviour) | β (Content) | γ (Search) | MRR@20 | F1@20 |
| ---: | ---: | ---: | ---: | ---: |
| 0.92 | 0.05 | 0.03 | 0.16597 | 0.05043 |
| 0.85 | 0.10 | 0.05 | 0.16523 | 0.04967 |
| 0.80 | 0.10 | 0.10 | 0.16503 | 0.04949 |
| 0.75 | 0.15 | 0.10 | 0.16394 | 0.04848 |

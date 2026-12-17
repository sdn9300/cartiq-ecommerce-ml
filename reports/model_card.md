# CartIQ Model Cards — Production Selection (`v1.0.0`)

## Model A — Purchase Intent Classifier (`purchase_intent_v1.0.0`)
- **Selected Architecture**: `lgbm_high_cap_127_sigmoid` (LightGBM + 3-fold session-grouped Sigmoid calibration)
- **Artifact**: `models/purchase_intent/selected_model.joblib` (`26.56` MB)
- **Intended Use**: Estimate `P(Y = 1 | H(t), X)` for the first cart-added product at pre-purchase checkpoints `T0..T10`.
- **Holdout (`test`) Performance (`130,531` snapshots)**:
  - ROC-AUC: `0.7045` (95% CI `0.6984–0.7111`)
  - PR-AUC: `0.3930` (95% CI `0.3827–0.4053`)
  - Log Loss: `0.4736` | Brier: `0.1525` | ECE: `0.0057`
  - Coveo Weighted Micro-F1 (`0.50`): `3.5523` | Operational F1 (`0.25`): `0.4400`

## Model B — Hybrid Session-Based Recommender (`recommender_hybrid_v1.0.0`)
- **Selected Architecture**: `HybridRecommender` (`α=0.92` Sparse Weighted/Transition CF + `β=0.05` Multimodal Text/Image Cosine + `γ=0.03` 50×50 Ridge Search Projection, with weighted popularity fallback)
- **Artifact**: `models/recommender/hybrid_recommender.joblib` (`61.38` MB)
- **Intended Use**: Retrieve and rank Top-5 / Top-10 / Top-20 next and subsequent catalog SKUs given an active session prefix and optional search query vector.
- **Holdout (`test`) Performance (`394,056` prefixes)**:
  - MRR@20: `0.16530` (95% CI `0.16440–0.16619`)
  - F1@20: `0.05035` | NDCG@20: `0.20323` | Coverage@20: `0.7167`
  - Warm MRR@20: `0.26612` | Cold-Start+Search MRR@20: `0.02618`

## Responsible Use & Limitations
- Coveo SIGIR eCommerce 2021 non-commercial research/educational license applies; raw data and embeddings must never be redistributed.
- Session-only scope (no persistent user identity); hashed SKUs and 10-quantile price buckets cannot be presented as actual product names or currency prices.
- Predictive propensity scores do not prove causal revenue uplift from promotions or discounts.

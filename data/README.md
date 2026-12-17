# Data Directory Governance

This directory follows a three-layer Medallion architecture (`raw/` -> `silver/` -> `gold/`).

## Licensing & Redistribution Restrictions
The **Coveo SIGIR eCommerce Challenge 2021** dataset is governed by Coveo's **Terms & Conditions**:
- Permitted **only for non-commercial research and educational purposes**.
- **Redistribution is strictly prohibited** (do not commit raw CSV files, processed Parquet tables, or raw embeddings to Git or any public host).
- **Reverse-engineering / de-anonymization is strictly prohibited**.

## Expected Local Layout (Git-Ignored)
- `data/raw/sample/`: Official sample files from Coveo's `start/` folder (`browsing_train_sample.csv`, `search_train_sample.csv`, `sku_to_content_sample.csv`).
- `data/raw/full/`: Full dataset CSV files (`browsing_train.csv`, `search_train.csv`, `sku_to_content.csv`), obtained directly by accepting Coveo's terms at https://www.coveo.com/en/ailabs/sigir-ecom-data-challenge.
- `data/silver/`: Cleaned, schema-validated, chronologically reconstructed Parquet tables (`fact_session_event`, `fact_search_event`, `dim_product`).
- `data/gold/`: Leakage-safe ML-ready feature tables, checkpoint snapshots, session-prefix examples, and train/validation/test split manifests.

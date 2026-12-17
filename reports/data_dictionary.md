# CartIQ Data Dictionary

This document covers the three source CSV schemas from the Coveo SIGIR eCommerce Challenge 2021 dataset, including empirical format observations verified on the official sample files (`data/raw/sample/`).

---

## 1. Source File: `browsing_train.csv` (Sample: `browsing_train_sample.csv`, 34 rows)

| Column | Raw Format / Type | Nulls in Sample | Description & Observed Caveats |
| :--- | :--- | :--- | :--- |
| `session_id_hash` | 64-char hex `string` | 0 / 34 | Hashed shopping session ID (30-minute inactivity session boundary). No persistent user ID exists across sessions. |
| `event_type` | `string` enum | 0 / 34 | Observed values in sample: `event_product` (10) and `pageview` (24). Note: Coveo's README table writes `{pageview, event}`, whereas actual CSV rows and JSON examples use `event_product`. |
| `product_action` | `string` enum (nullable) | 24 / 34 | Observed in sample: `detail` (10) and empty string (24, for `pageview` events). Full dataset also contains `add`, `purchase`, and `remove`. |
| `product_sku_hash` | 64-char hex `string` (nullable) | 24 / 34 | Populated on `event_product` rows; empty on plain `pageview` rows. |
| `server_timestamp_epoch_ms` | `int64` epoch ms | 0 / 34 | Millisecond epoch timestamp shifted by an unspecified number of weeks. Events in file are not guaranteed chronological, and paired `detail` + `pageview` events frequently share identical timestamps (9 tied timestamps across 2 sample sessions). |
| `hashed_url` | 64-char hex `string` | 0 / 34 | Hashed page URL. Do not treat as product identity. |

---

## 2. Source File: `search_train.csv` (Sample: `search_train_sample.csv`, 10 rows)

| Column | Raw Format / Type | Nulls in Sample | Description & Observed Caveats |
| :--- | :--- | :--- | :--- |
| `session_id_hash` | 64-char hex `string` | 0 / 10 | Hashed shopping session ID. In the sample files, search sessions have 0 overlap with `browsing_train_sample.csv`. |
| `query_vector` | JSON `list[float]` (dim=50) | 0 / 10 | 50-dimensional dense query embedding compatible with `description_vector`. |
| `clicked_skus_hash` | Python-literal `list[str]` (nullable) | 10 / 10 | Products clicked from search results. Empty in all 10 sample rows; when populated, formatted as Python list repr (`['hash', ...]`). |
| `product_skus_hash` | Python-literal `list[str]` (nullable) | 3 / 10 | Returned search result SKUs (3 to 25 items in the 7 populated sample rows). Formatted with single quotes (`ast.literal_eval`), **not** valid JSON. |
| `server_timestamp_epoch_ms` | `int64` epoch ms | 0 / 10 | Week-shifted millisecond epoch timestamp. |

---

## 3. Source File: `sku_to_content.csv` (Sample: `sku_to_content_sample.csv`, 4 rows)

| Column | Raw Format / Type | Nulls in Sample | Description & Observed Caveats |
| :--- | :--- | :--- | :--- |
| `product_sku_hash` | 64-char hex `string` | 0 / 4 | Hashed product SKU identifier. |
| `description_vector` | JSON `list[float]` (dim=50, nullable) | 2 / 4 | 50-dimensional dense text representation (compatible with `query_vector`). Missing for 2 of 4 sample SKUs. |
| `category_hash` | `/`-delimited 64-char hashes (nullable) | 2 / 4 | 3-level hashed category hierarchy in populated sample rows (`cat1/cat2/cat3`). |
| `image_vector` | JSON `list[float]` (dim=50, nullable) | 2 / 4 | 50-dimensional dense image representation. Missing for 2 of 4 sample SKUs. |
| `price_bucket` | float-string in `1.0`..`10.0` (nullable) | 2 / 4 | 10-quantile price bucket stored as float text (`"7.0"`, `"2.0"`), not plain integers. Must be parsed via `float` -> `int` validation. |

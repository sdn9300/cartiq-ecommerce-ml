# CartIQ Phase 2 Data Quality Report

- **Generated (UTC)**: `2026-12-05T20:29:58.512283+00:00`
- **Silver Directory**: `data/silver/full`

## 1. Ingestion, Validity & Deduplication Summary

| Table | Raw Rows | Quarantined | Exact Duplicates Removed | Retained Rows | Distinct Sessions / SKUs |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `fact_session_event` | 36,079,307 | 0 | 1,800 | 36,077,507 | 4,934,699 sessions |
| `fact_search_event` | 819,516 | 0 | 2 | 819,514 | 550,100 sessions |
| `dim_product` | 66,386 | 0 | 0 | 66,386 | 66,386 SKUs |

## 2. Sequence & Consistency Checks
- **Unified timeline rows (`fact_unified_session_timeline`)**: 36,897,021
- **Browsing timestamp ties flagged**: 19,548,996
- **Paired PDP `detail` + `pageview` rows flagged**: 9,763,112
- **Rows reordered relative to raw file position**: 338

### Event Type × Product Action Distribution
| `event_type` | `product_action` | Count |
| :--- | :--- | ---: |
| `pageview` | `<EMPTY>` | 25,646,976 |
| `event_product` | `detail` | 9,707,556 |
| `event_product` | `add` | 329,542 |
| `event_product` | `remove` | 316,232 |
| `event_product` | `purchase` | 77,201 |

## 3. Referential Integrity & Vector/Metadata Completeness
- **Browsing SKUs found in `dim_product`**: 57,483 / 57,483
- **Browsing & Search session overlap**: 474,117
- **Catalog products with any metadata**: 32,052 / 66,386
- **Catalog products with 50-dim `description_vector`**: 31,950 / 66,386
- **Catalog products with 50-dim `image_vector`**: 28,370 / 66,386
- **Total quarantined rows**: 0

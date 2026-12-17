-- DuckDB SQL analytical query: Product interaction & catalog coverage summary.
-- Intended for Phase 3+ Gold product-feature generation from Silver tables.

SELECT
    b.product_sku_hash,
    COUNT(*) FILTER (WHERE b.product_action = 'detail') AS detail_count,
    COUNT(*) FILTER (WHERE b.product_action = 'add') AS add_count,
    COUNT(*) FILTER (WHERE b.product_action = 'purchase') AS purchase_count,
    COUNT(*) FILTER (WHERE b.product_action = 'remove') AS remove_count,
    COUNT(DISTINCT b.session_id_hash) AS distinct_sessions,
    ANY_VALUE(p.category_hash) AS category_hash,
    ANY_VALUE(p.price_bucket) AS price_bucket,
    COALESCE(ANY_VALUE(p.has_any_metadata), FALSE) AS has_catalog_metadata
FROM read_parquet('{{BROWSING_PARQUET}}') AS b
LEFT JOIN read_parquet('{{CATALOG_PARQUET}}') AS p
    ON b.product_sku_hash = p.product_sku_hash
WHERE b.product_sku_hash IS NOT NULL
GROUP BY b.product_sku_hash
ORDER BY detail_count DESC, add_count DESC;

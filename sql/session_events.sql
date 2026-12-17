-- DuckDB SQL transformation: Reconstruct unified chronological session timelines
-- combining browsing events, search events, and product catalog metadata flags.

COPY (
    WITH browsing_enriched AS (
        SELECT
            b.event_id AS unified_event_id,
            b.session_id_hash,
            b.event_timestamp,
            FALSE AS is_search,
            b.event_type,
            b.product_action,
            b.product_sku_hash,
            b.hashed_url,
            CAST(NULL AS INTEGER) AS search_returned_count,
            CAST(NULL AS INTEGER) AS search_clicked_count,
            p.category_hash,
            p.price_bucket,
            COALESCE(p.has_any_metadata, FALSE) AS has_product_metadata,
            b.is_paired_pdp_pageview,
            b.data_quality_flag,
            0 AS event_source_rank,
            b.source_record_number
        FROM read_parquet('{{BROWSING_PARQUET}}') AS b
        LEFT JOIN read_parquet('{{CATALOG_PARQUET}}') AS p
            ON b.product_sku_hash = p.product_sku_hash
    ),
    search_enriched AS (
        SELECT
            s.search_event_id AS unified_event_id,
            s.session_id_hash,
            s.event_timestamp,
            TRUE AS is_search,
            'search' AS event_type,
            '' AS product_action,
            CAST(NULL AS VARCHAR) AS product_sku_hash,
            CAST(NULL AS VARCHAR) AS hashed_url,
            s.returned_count AS search_returned_count,
            s.clicked_count AS search_clicked_count,
            CAST(NULL AS VARCHAR) AS category_hash,
            CAST(NULL AS TINYINT) AS price_bucket,
            FALSE AS has_product_metadata,
            FALSE AS is_paired_pdp_pageview,
            'ok' AS data_quality_flag,
            1 AS event_source_rank,
            s.source_record_number
        FROM read_parquet('{{SEARCH_PARQUET}}') AS s
    ),
    combined AS (
        SELECT * FROM browsing_enriched
        UNION ALL
        SELECT * FROM search_enriched
    )
    SELECT
        unified_event_id,
        session_id_hash,
        event_timestamp,
        ROW_NUMBER() OVER (
            PARTITION BY session_id_hash
            ORDER BY event_timestamp, event_source_rank, source_record_number
        ) AS timeline_sequence,
        is_search,
        event_type,
        product_action,
        product_sku_hash,
        hashed_url,
        search_returned_count,
        search_clicked_count,
        category_hash,
        price_bucket,
        has_product_metadata,
        is_paired_pdp_pageview,
        data_quality_flag
    FROM combined
    ORDER BY session_id_hash, timeline_sequence
) TO '{{TIMELINE_PARQUET}}' (FORMAT PARQUET, COMPRESSION ZSTD);

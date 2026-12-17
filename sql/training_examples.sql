-- DuckDB SQL analytical query: Identify candidate sessions containing add-to-cart anchors
-- and summarize session-level event horizons for Phase 3 target construction.

WITH session_bounds AS (
    SELECT
        session_id_hash,
        MIN(event_timestamp) AS session_start_ms,
        MAX(event_timestamp) AS session_end_ms,
        COUNT(*) AS total_events,
        COUNT(*) FILTER (WHERE is_search) AS search_events,
        COUNT(*) FILTER (WHERE product_action = 'detail') AS detail_events,
        COUNT(*) FILTER (WHERE product_action = 'add') AS add_events,
        COUNT(*) FILTER (WHERE product_action = 'purchase') AS purchase_events,
        COUNT(*) FILTER (WHERE product_action = 'remove') AS remove_events,
        MIN(timeline_sequence) FILTER (WHERE product_action = 'add') AS first_add_seq,
        MIN(timeline_sequence) FILTER (WHERE product_action = 'purchase') AS first_purchase_seq
    FROM read_parquet('{{TIMELINE_PARQUET}}')
    GROUP BY session_id_hash
)
SELECT
    *,
    (session_end_ms - session_start_ms) AS session_duration_ms,
    (add_events > 0) AS is_cart_session,
    (
        add_events > 0
        AND first_purchase_seq IS NOT NULL
        AND first_purchase_seq > first_add_seq
    ) AS has_post_add_purchase
FROM session_bounds
ORDER BY session_id_hash;

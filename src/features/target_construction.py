"""Session reconstruction, cart-intent target construction, and point-in-time features."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

OFFICIAL_CHECKPOINTS = (0, 2, 4, 6, 8, 10)
DEFAULT_SPLIT_SEED = 42


@dataclass(frozen=True)
class ProductMetadata:
    """Catalog metadata entry used during point-in-time feature extraction."""

    category_level_1: str | None = None
    price_bucket: int | None = None
    has_any_metadata: bool = False
    has_description_vector: bool = False
    has_image_vector: bool = False
    description_unit_vector: tuple[float, ...] | None = None


@dataclass(frozen=True)
class BrowsingEvent:
    """Normalized session timeline event (browsing or search) for target/feature construction."""

    session_id_hash: str
    event_type: str
    product_action: str
    product_sku_hash: str
    server_timestamp_epoch_ms: int
    hashed_url: str
    source_record_number: int
    is_search: bool = False
    is_paired_pdp_pageview: bool = False
    category_level_1: str | None = None
    search_returned_products: tuple[str, ...] = field(default_factory=tuple)
    search_clicked_products: tuple[str, ...] = field(default_factory=tuple)
    query_unit_vector: tuple[float, ...] | None = None


@dataclass(frozen=True)
class CartCheckpointExample:
    """Single point-in-time cart-intent prediction snapshot."""

    session_id_hash: str
    target_product_sku: str
    first_add_timestamp_ms: int
    checkpoint: int
    sku_purchase_target: int
    session_purchase_target: int
    has_timestamp_tie: bool
    features: dict[str, float | int | str | bool | None]


@dataclass(frozen=True)
class TargetExtractionOutcome:
    """Result of extracting cart-intent snapshots for one session."""

    snapshots: tuple[CartCheckpointExample, ...]
    exclusion_reason: str | None = None


def normalize_unit_vector(vec: Sequence[float] | None) -> tuple[float, ...] | None:
    """Return L2-normalized vector tuple, or None if missing/zero-norm."""
    if not vec:
        return None
    norm_sq = sum(float(x) * float(x) for x in vec)
    if norm_sq <= 0.0 or not math.isfinite(norm_sq):
        return None
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return tuple(float(x) * inv_norm for x in vec)


def cosine_sim_unit(u: Sequence[float] | None, v: Sequence[float] | None) -> float | None:
    """Compute dot product of two pre-normalized unit vectors."""
    if u is None or v is None or len(u) != len(v):
        return None
    return float(sum(a * b for a, b in zip(u, v)))


def assign_session_split(
    session_id_hash: str,
    seed: int = DEFAULT_SPLIT_SEED,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
) -> str:
    """Deterministically assign a session to train/val/test without session leakage."""
    digest = hashlib.blake2b(f"{seed}:{session_id_hash}".encode("utf-8"), digest_size=8).digest()
    bucket = int.from_bytes(digest, "big") % 10000
    train_cut = int(round(train_ratio * 10000))
    val_cut = int(round((train_ratio + val_ratio) * 10000))
    if bucket < train_cut:
        return "train"
    if bucket < val_cut:
        return "val"
    return "test"


def reconstruct_session_events(events: Iterable[BrowsingEvent]) -> list[BrowsingEvent]:
    """Sort session events chronologically with deterministic source-order tie-breaking."""
    return sorted(
        events,
        key=lambda e: (e.server_timestamp_epoch_ms, 1 if e.is_search else 0, e.source_record_number),
    )


def _compute_point_in_time_features(
    observed: list[BrowsingEvent],
    first_add_idx: int,
    target_sku: str,
    checkpoint: int,
    target_meta: ProductMetadata | None,
) -> dict[str, float | int | str | bool | None]:
    """Compute strictly causal Section 15 A-E features using only ``observed`` events."""
    first_ts = observed[0].server_timestamp_epoch_ms
    cutoff_ts = observed[-1].server_timestamp_epoch_ms
    first_add_ts = observed[first_add_idx].server_timestamp_epoch_ms

    detail_events = [e for e in observed if e.product_action == "detail"]
    add_events = [e for e in observed if e.product_action == "add"]
    remove_events = [e for e in observed if e.product_action == "remove"]
    pageview_events = [e for e in observed if e.event_type == "pageview"]
    search_events = [e for e in observed if e.is_search]
    non_paired_count = sum(1 for e in observed if not e.is_paired_pdp_pageview)

    unique_viewed = {e.product_sku_hash for e in detail_events if e.product_sku_hash}
    unique_added = {e.product_sku_hash for e in add_events if e.product_sku_hash}
    distinct_categories = {e.category_level_1 for e in observed if e.category_level_1}

    target_views = sum(1 for e in detail_events if e.product_sku_hash == target_sku)
    target_adds = sum(1 for e in add_events if e.product_sku_hash == target_sku)
    target_removes = sum(1 for e in remove_events if e.product_sku_hash == target_sku)
    target_removed_after_add = int(
        any(
            e.product_action == "remove" and e.product_sku_hash == target_sku
            for e in observed[first_add_idx + 1 :]
        )
    )

    total_details = len(detail_events)
    target_interest_ratio = target_views / total_details if total_details > 0 else 0.0
    target_views_per_event = target_views / len(observed)

    # Temporal features
    product_events = [e for e in observed if e.product_action]
    last_product_ts = product_events[-1].server_timestamp_epoch_ms if product_events else cutoff_ts

    prior_target_events = [
        e.server_timestamp_epoch_ms
        for e in observed[:first_add_idx]
        if e.product_sku_hash == target_sku
    ]
    time_since_prev_target = (
        first_add_ts - prior_target_events[-1] if prior_target_events else -1
    )

    cart_timestamps = [
        e.server_timestamp_epoch_ms
        for e in observed
        if e.product_action in ("add", "remove")
    ]
    if len(cart_timestamps) >= 2:
        mean_cart_gap = (cart_timestamps[-1] - cart_timestamps[0]) / (len(cart_timestamps) - 1)
    else:
        mean_cart_gap = -1.0

    # Search features strictly up to cutoff
    search_returned_total = sum(len(e.search_returned_products) for e in search_events)
    search_clicked_total = sum(len(e.search_clicked_products) for e in search_events)
    search_ctr = search_clicked_total / search_returned_total if search_returned_total > 0 else 0.0
    target_in_search = int(
        any(target_sku in e.search_returned_products for e in search_events)
    )
    target_clicked_search = int(
        any(target_sku in e.search_clicked_products for e in search_events)
    )
    has_search_before_add = int(any(e.is_search for e in observed[:first_add_idx]))

    target_desc_vec = target_meta.description_unit_vector if target_meta else None
    sims = [
        sim
        for e in search_events
        if (sim := cosine_sim_unit(e.query_unit_vector, target_desc_vec)) is not None
    ]
    max_search_sim = round(max(sims), 6) if sims else None
    mean_search_sim = round(sum(sims) / len(sims), 6) if sims else None

    return {
        # Session-level (A)
        "event_count": len(observed),
        "non_paired_event_count": non_paired_count,
        "unique_products_viewed": len(unique_viewed),
        "product_detail_count": total_details,
        "pageview_count": len(pageview_events),
        "search_count": len(search_events),
        "cart_item_count": len(add_events),
        "unique_products_added": len(unique_added),
        "remove_count": len(remove_events),
        "elapsed_session_time_ms": cutoff_ts - first_ts,
        "events_after_first_add": checkpoint,
        # Product-level (B)
        "target_product_views": target_views,
        "target_product_additions": target_adds,
        "target_product_remove_count": target_removes,
        "target_product_interest_ratio": round(target_interest_ratio, 6),
        "target_product_price_bucket": target_meta.price_bucket if target_meta else None,
        "target_product_has_metadata": target_meta.has_any_metadata if target_meta else False,
        "target_product_has_desc_vec": target_meta.has_description_vector if target_meta else False,
        "target_product_has_img_vec": target_meta.has_image_vector if target_meta else False,
        "target_product_category_l1": target_meta.category_level_1 if target_meta else None,
        # Search (C)
        "search_returned_total": search_returned_total,
        "search_clicked_total": search_clicked_total,
        "search_ctr": round(search_ctr, 6),
        "target_appeared_in_search_results": target_in_search,
        "target_clicked_from_search": target_clicked_search,
        "max_search_target_cosine_sim": max_search_sim,
        "mean_search_target_cosine_sim": mean_search_sim,
        # Temporal (D)
        "time_to_first_add_ms": first_add_ts - first_ts,
        "time_since_first_add_ms": cutoff_ts - first_add_ts,
        "time_since_last_product_ms": cutoff_ts - last_product_ts,
        "time_since_prev_target_interaction_ms": time_since_prev_target,
        "time_between_cart_events_ms": round(mean_cart_gap, 3),
        # Interaction (E)
        "target_views_per_session_event": round(target_views_per_event, 6),
        "has_search_before_first_add": has_search_before_add,
        "repeated_target_detail_flag": int(target_views >= 2),
        "distinct_categories_explored": len(distinct_categories),
        "target_removed_after_add_flag": target_removed_after_add,
    }


def extract_cart_snapshots(
    events: Iterable[BrowsingEvent],
    checkpoints: tuple[int, ...] = OFFICIAL_CHECKPOINTS,
    catalog_lookup: Mapping[str, ProductMetadata] | None = None,
) -> TargetExtractionOutcome:
    """Extract leakage-safe checkpoint snapshots for the first add-to-cart anchor."""
    ordered = reconstruct_session_events(events)
    if not ordered:
        return TargetExtractionOutcome(snapshots=(), exclusion_reason="empty_session")

    has_tie = len({e.server_timestamp_epoch_ms for e in ordered}) < len(ordered)

    add_indices = [i for i, e in enumerate(ordered) if e.product_action == "add"]
    if not add_indices:
        return TargetExtractionOutcome(snapshots=(), exclusion_reason="no_add_event")

    first_add_idx = add_indices[0]
    first_add_event = ordered[first_add_idx]
    target_sku = first_add_event.product_sku_hash.strip()
    if not target_sku:
        return TargetExtractionOutcome(snapshots=(), exclusion_reason="missing_target_sku")

    first_add_ts = first_add_event.server_timestamp_epoch_ms

    prior_purchases = [
        e for e in ordered[:first_add_idx] if e.product_action == "purchase"
    ]
    if prior_purchases:
        return TargetExtractionOutcome(
            snapshots=(), exclusion_reason="purchase_before_first_add"
        )

    subsequent_events = ordered[first_add_idx + 1 :]
    same_ts_purchases = [
        e
        for e in subsequent_events
        if e.product_action == "purchase" and e.server_timestamp_epoch_ms == first_add_ts
    ]
    if same_ts_purchases:
        return TargetExtractionOutcome(
            snapshots=(), exclusion_reason="purchase_add_timestamp_tie"
        )

    subsequent_purchase_indices = [
        i
        for i, e in enumerate(ordered)
        if i > first_add_idx and e.product_action == "purchase"
    ]
    first_purchase_idx = (
        subsequent_purchase_indices[0] if subsequent_purchase_indices else len(ordered)
    )

    sku_purchase_target = int(
        any(
            ordered[i].product_sku_hash == target_sku
            for i in subsequent_purchase_indices
        )
    )
    session_purchase_target = int(len(subsequent_purchase_indices) > 0)
    target_meta = catalog_lookup.get(target_sku) if catalog_lookup else None

    snapshots: list[CartCheckpointExample] = []
    for k in checkpoints:
        cutoff_idx = first_add_idx + k
        if cutoff_idx >= first_purchase_idx:
            continue
        observed = ordered[: cutoff_idx + 1]
        features = _compute_point_in_time_features(
            observed=observed,
            first_add_idx=first_add_idx,
            target_sku=target_sku,
            checkpoint=k,
            target_meta=target_meta,
        )
        snapshots.append(
            CartCheckpointExample(
                session_id_hash=first_add_event.session_id_hash,
                target_product_sku=target_sku,
                first_add_timestamp_ms=first_add_ts,
                checkpoint=k,
                sku_purchase_target=sku_purchase_target,
                session_purchase_target=session_purchase_target,
                has_timestamp_tie=has_tie,
                features=features,
            )
        )

    return TargetExtractionOutcome(snapshots=tuple(snapshots), exclusion_reason=None)

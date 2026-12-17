"""Unit tests for session reconstruction, target construction, and leakage prevention."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from src.features.target_construction import (
    BrowsingEvent,
    extract_cart_snapshots,
    reconstruct_session_events,
)

SAMPLE_DIR = Path(__file__).resolve().parents[1] / "data" / "raw" / "sample"
SAMPLE_DATA_EXISTS = (SAMPLE_DIR / "browsing_train_sample.csv").exists()


def _ev(
    seq: int,
    ts: int,
    action: str = "",
    sku: str = "",
    event_type: str = "pageview",
    sid: str = "sess_1",
) -> BrowsingEvent:
    return BrowsingEvent(
        session_id_hash=sid,
        event_type=event_type if not action else "event_product",
        product_action=action,
        product_sku_hash=sku,
        server_timestamp_epoch_ms=ts,
        hashed_url="url_hash",
        source_record_number=seq,
    )


def test_out_of_order_events_are_sorted_deterministically() -> None:
    events = [
        _ev(seq=2, ts=2000, action="add", sku="sku_a"),
        _ev(seq=0, ts=1000, action="detail", sku="sku_a"),
        _ev(seq=1, ts=1000, event_type="pageview"),
    ]
    ordered = reconstruct_session_events(events)
    assert [e.source_record_number for e in ordered] == [0, 1, 2]


def test_sku_specific_vs_session_purchase_target_and_cutoff() -> None:
    # Sequence: detail(sku_a), add(sku_a) [idx 1], detail(sku_b), pageview, detail(sku_b), purchase(sku_b) [idx 5]
    events = [
        _ev(0, 1000, action="detail", sku="sku_a"),
        _ev(1, 2000, action="add", sku="sku_a"),
        _ev(2, 3000, action="detail", sku="sku_b"),
        _ev(3, 4000, event_type="pageview"),
        _ev(4, 5000, action="detail", sku="sku_b"),
        _ev(5, 6000, action="purchase", sku="sku_b"),
    ]
    outcome = extract_cart_snapshots(events)
    assert outcome.exclusion_reason is None
    # Checkpoints allowed before purchase at idx=5 (first_add_idx=1 -> k in {0, 2}, k=4 hits idx=5 so excluded)
    assert [s.checkpoint for s in outcome.snapshots] == [0, 2]
    for snap in outcome.snapshots:
        assert snap.target_product_sku == "sku_a"
        assert snap.sku_purchase_target == 0
        assert snap.session_purchase_target == 1


def test_matching_sku_purchase_sets_both_targets_to_one() -> None:
    events = [
        _ev(0, 1000, action="detail", sku="sku_a"),
        _ev(1, 2000, action="add", sku="sku_a"),
        _ev(2, 3000, event_type="pageview"),
        _ev(3, 4000, event_type="pageview"),
        _ev(4, 5000, action="purchase", sku="sku_a"),
    ]
    outcome = extract_cart_snapshots(events)
    assert outcome.exclusion_reason is None
    assert [s.checkpoint for s in outcome.snapshots] == [0, 2]
    assert all(s.sku_purchase_target == 1 for s in outcome.snapshots)
    assert all(s.session_purchase_target == 1 for s in outcome.snapshots)


def test_ambiguous_and_missing_add_sessions_are_excluded() -> None:
    # No add event
    assert extract_cart_snapshots([_ev(0, 1000, action="detail", sku="sku_a")]).exclusion_reason == "no_add_event"
    # Add with missing SKU
    assert extract_cart_snapshots([_ev(0, 1000, action="add", sku="")]).exclusion_reason == "missing_target_sku"
    # Purchase before add
    assert (
        extract_cart_snapshots(
            [
                _ev(0, 1000, action="purchase", sku="sku_a"),
                _ev(1, 2000, action="add", sku="sku_a"),
            ]
        ).exclusion_reason
        == "purchase_before_first_add"
    )
    # Purchase and add at identical timestamp
    assert (
        extract_cart_snapshots(
            [
                _ev(0, 1000, action="add", sku="sku_a"),
                _ev(1, 1000, action="purchase", sku="sku_a"),
            ]
        ).exclusion_reason
        == "purchase_add_timestamp_tie"
    )


def test_point_in_time_features_have_no_future_leakage() -> None:
    base_prefix = [
        _ev(0, 1000, action="detail", sku="sku_a"),
        _ev(1, 2000, action="add", sku="sku_a"),
        _ev(2, 3000, event_type="pageview"),
        _ev(3, 4000, action="detail", sku="sku_b"),
    ]
    # Variant A: abandons after T2
    variant_a = base_prefix + [
        _ev(4, 5000, action="remove", sku="sku_a"),
        _ev(5, 6000, event_type="pageview"),
    ]
    # Variant B: adds extra items and purchases later
    variant_b = base_prefix + [
        _ev(4, 5000, action="add", sku="sku_b"),
        _ev(5, 9000, action="purchase", sku="sku_a"),
    ]
    snaps_a = {s.checkpoint: s for s in extract_cart_snapshots(variant_a).snapshots}
    snaps_b = {s.checkpoint: s for s in extract_cart_snapshots(variant_b).snapshots}

    assert snaps_a[0].features == snaps_b[0].features
    assert snaps_a[2].features == snaps_b[2].features
    assert snaps_a[0].sku_purchase_target == 0
    assert snaps_b[0].sku_purchase_target == 1


@pytest.mark.skipif(not SAMPLE_DATA_EXISTS, reason="Official Coveo sample CSVs not checked into repo")
def test_sample_browsing_sessions_reconstruct_cleanly() -> None:
    sessions: dict[str, list[BrowsingEvent]] = {}
    with (SAMPLE_DIR / "browsing_train_sample.csv").open("r", encoding="utf-8", newline="") as f:
        for idx, row in enumerate(csv.DictReader(f)):
            ev = BrowsingEvent(
                session_id_hash=row["session_id_hash"],
                event_type=row["event_type"],
                product_action=row["product_action"],
                product_sku_hash=row["product_sku_hash"],
                server_timestamp_epoch_ms=int(row["server_timestamp_epoch_ms"]),
                hashed_url=row["hashed_url"],
                source_record_number=idx,
            )
            sessions.setdefault(ev.session_id_hash, []).append(ev)

    assert len(sessions) == 2
    for sid, evs in sessions.items():
        outcome = extract_cart_snapshots(evs)
        assert outcome.exclusion_reason == "no_add_event"

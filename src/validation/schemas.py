"""Schema contracts, parsers, and data-quality checks for raw Coveo CSV files."""

from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import dataclass

BROWSING_COLUMNS = (
    "session_id_hash",
    "event_type",
    "product_action",
    "product_sku_hash",
    "server_timestamp_epoch_ms",
    "hashed_url",
)

SEARCH_COLUMNS = (
    "session_id_hash",
    "query_vector",
    "clicked_skus_hash",
    "product_skus_hash",
    "server_timestamp_epoch_ms",
)

CATALOG_COLUMNS = (
    "product_sku_hash",
    "description_vector",
    "category_hash",
    "image_vector",
    "price_bucket",
)

VALID_EVENT_TYPES = frozenset({"pageview", "event_product", "event"})
VALID_PRODUCT_ACTIONS = frozenset({"", "detail", "add", "purchase", "remove"})
EXPECTED_VECTOR_DIM = 50
_HEX64_RE = re.compile(r"^[0-9a-fA-F]{64}$")


@dataclass(frozen=True)
class SchemaValidationResult:
    """Result of validating a CSV header against its expected column contract."""

    is_valid: bool
    missing_columns: tuple[str, ...]
    unexpected_columns: tuple[str, ...]


def validate_columns(actual_columns: list[str] | tuple[str, ...], expected_columns: tuple[str, ...]) -> SchemaValidationResult:
    """Check that all expected columns are present and report unexpected columns."""
    actual_set = set(actual_columns)
    expected_set = set(expected_columns)
    missing = tuple(c for c in expected_columns if c not in actual_set)
    unexpected = tuple(c for c in actual_columns if c not in expected_set)
    return SchemaValidationResult(
        is_valid=(len(missing) == 0 and len(unexpected) == 0),
        missing_columns=missing,
        unexpected_columns=unexpected,
    )


def is_valid_hash64(value: str | None) -> bool:
    """Return True if value is a 64-character hexadecimal SHA-256-style identifier."""
    return bool(value and _HEX64_RE.match(value.strip()))


def parse_epoch_ms(raw: str | int | None) -> int:
    """Parse and validate a non-negative millisecond epoch timestamp."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        raise ValueError("Missing timestamp")
    ts = int(raw)
    if ts <= 0:
        raise ValueError(f"Invalid non-positive timestamp: {ts}")
    return ts


def parse_dense_vector(raw: str | None, expected_dim: int = EXPECTED_VECTOR_DIM) -> list[float] | None:
    """Parse a JSON-encoded dense vector and verify dimension and finiteness."""
    if raw is None or not raw.strip():
        return None
    parsed = json.loads(raw)
    if not isinstance(parsed, list):
        raise ValueError("Vector field did not parse to a list")
    if len(parsed) != expected_dim:
        raise ValueError(f"Expected vector dimension {expected_dim}, got {len(parsed)}")
    vec = [float(x) for x in parsed]
    if any(not math.isfinite(x) for x in vec):
        raise ValueError("Vector contains NaN or infinite values")
    return vec


def parse_sku_hash_list(raw: str | None) -> list[str]:
    """Parse a Python-literal list string of SKU hashes (e.g. ``['abc', ...]``)."""
    if raw is None or not raw.strip():
        return []
    parsed = ast.literal_eval(raw)
    if not isinstance(parsed, list):
        raise ValueError("SKU list field did not parse to a list")
    return [str(item) for item in parsed]


def parse_price_bucket(raw: str | float | int | None) -> int | None:
    """Parse a 10-quantile price bucket (stored as '7.0' or '7') into an integer 1..10."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    val = float(raw)
    if not math.isfinite(val) or not val.is_integer():
        raise ValueError(f"Invalid price_bucket value: {raw!r}")
    bucket = int(val)
    if not 1 <= bucket <= 10:
        raise ValueError(f"price_bucket out of 1..10 range: {bucket}")
    return bucket

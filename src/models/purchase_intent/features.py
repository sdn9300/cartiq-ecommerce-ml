"""Shared feature contracts, Gold Parquet loader, and preprocessing pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import duckdb
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC_FEATURES: tuple[str, ...] = (
    "event_count",
    "non_paired_event_count",
    "unique_products_viewed",
    "product_detail_count",
    "pageview_count",
    "search_count",
    "cart_item_count",
    "unique_products_added",
    "remove_count",
    "elapsed_session_time_ms",
    "events_after_first_add",
    "target_product_views",
    "target_product_additions",
    "target_product_remove_count",
    "target_product_interest_ratio",
    "target_product_price_bucket",
    "search_returned_total",
    "search_clicked_total",
    "search_ctr",
    "target_appeared_in_search_results",
    "target_clicked_from_search",
    "max_search_target_cosine_sim",
    "mean_search_target_cosine_sim",
    "time_to_first_add_ms",
    "time_since_first_add_ms",
    "time_since_last_product_ms",
    "time_since_prev_target_interaction_ms",
    "time_between_cart_events_ms",
    "target_views_per_session_event",
    "has_search_before_first_add",
    "repeated_target_detail_flag",
    "distinct_categories_explored",
    "target_removed_after_add_flag",
)

BOOLEAN_FEATURES: tuple[str, ...] = (
    "target_product_has_metadata",
    "target_product_has_desc_vec",
    "target_product_has_img_vec",
)

CATEGORICAL_FEATURES: tuple[str, ...] = ("target_product_category_l1",)

ALL_FEATURE_COLUMNS: tuple[str, ...] = NUMERIC_FEATURES + BOOLEAN_FEATURES + CATEGORICAL_FEATURES
TARGET_COLUMN = "sku_purchase_target"
SENSITIVITY_TARGET_COLUMN = "session_purchase_target"


def load_gold_split(
    gold_parquet: Path,
    split_name: str,
    target_col: str = TARGET_COLUMN,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load one partition ('train', 'val', or 'test') from Gold Parquet with compact dtypes."""
    if split_name not in ("train", "val", "test"):
        raise ValueError(f"Unsupported split_name: {split_name!r}")

    select_cols = list(ALL_FEATURE_COLUMNS) + ["checkpoint", target_col]
    col_sql = ", ".join(f'"{c}"' for c in select_cols)
    con = duckdb.connect(database=":memory:")
    df = con.execute(
        f"""
        SELECT {col_sql}
        FROM read_parquet('{gold_parquet.as_posix()}')
        WHERE split_assignment = '{split_name}'
        """
    ).df()
    con.close()

    for col in NUMERIC_FEATURES + BOOLEAN_FEATURES:
        df[col] = df[col].astype("float32")
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype("object")

    X = df[list(ALL_FEATURE_COLUMNS)]
    y = df[target_col].astype("int8")
    checkpoints = df["checkpoint"].astype("int16")
    return X, y, checkpoints


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build leakage-safe sklearn preprocessor for numeric, boolean, and categorical columns."""
    num_and_bool_cols = list(NUMERIC_FEATURES) + list(BOOLEAN_FEATURES)
    num_steps: list[tuple[str, object]] = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="__MISSING__")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", Pipeline(steps=num_steps), num_and_bool_cols),
            ("cat", cat_pipe, list(CATEGORICAL_FEATURES)),
        ],
        remainder="drop",
    )


def get_transformed_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract clean output feature names from a fitted ColumnTransformer."""
    names: list[str] = []
    for name, trans, cols in preprocessor.transformers_:
        if name == "remainder":
            continue
        if hasattr(trans, "get_feature_names_out"):
            names.extend(str(f) for f in trans.get_feature_names_out(cols))
        else:
            names.extend(str(c) for c in cols)
    return names

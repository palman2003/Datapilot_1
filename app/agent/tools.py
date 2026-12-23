"""
Tool-based reasoning surface for DataPilot.

Each function below is exposed to the LLM as a callable tool via
LangChain's @tool decorator. The agent (see graph.py) dynamically
decides WHICH of these to call and in WHAT order based on the
dataset's characteristics and the user's stated objective -- that
dynamic selection is the "agentic" part of the system.

All tools operate on a DataFrame that's looked up from the in-memory
session store by session_id, so the LLM only ever needs to pass IDs
and column names -- never raw data -- keeping tool-call payloads small.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from langchain_core.tools import tool

from app.services.session_store import session_store
from app.utils.serialization import to_jsonable


def _get_df(session_id: str) -> pd.DataFrame:
    return session_store.require(session_id).df


@tool
def profile_dataset(session_id: str) -> dict:
    """Get a high-level profile of the dataset: shape, column names,
    dtypes, memory usage, and a small sample of rows. Always a good
    first call on a new dataset to understand its shape and structure."""
    df = _get_df(session_id)
    sample = df.head(5)
    return to_jsonable(
        {
            "n_rows": df.shape[0],
            "n_columns": df.shape[1],
            "columns": list(df.columns),
            "dtypes": {c: str(t) for c, t in df.dtypes.items()},
            "memory_usage_mb": round(df.memory_usage(deep=True).sum() / (1024 * 1024), 3),
            "sample_rows": sample,
        }
    )


@tool
def detect_missing_values(session_id: str) -> dict:
    """Detect missing/null values per column: count and percentage,
    sorted with the most-affected columns first. Use this to identify
    data quality issues around completeness."""
    df = _get_df(session_id)
    total = len(df)
    missing_count = df.isna().sum()
    missing_pct = (missing_count / total * 100).round(2) if total else missing_count * 0
    result = (
        pd.DataFrame({"missing_count": missing_count, "missing_pct": missing_pct})
        .sort_values("missing_count", ascending=False)
    )
    result = result[result["missing_count"] > 0]
    return to_jsonable(
        {
            "total_rows": total,
            "columns_with_missing": result.reset_index().rename(columns={"index": "column"}),
            "total_missing_cells": int(missing_count.sum()),
        }
    )


@tool
def detect_duplicates(session_id: str) -> dict:
    """Detect fully duplicated rows in the dataset. Returns the count
    and percentage of duplicate rows, and a sample of duplicate indices."""
    df = _get_df(session_id)
    dup_mask = df.duplicated(keep="first")
    n_dupes = int(dup_mask.sum())
    return to_jsonable(
        {
            "duplicate_row_count": n_dupes,
            "duplicate_pct": round(n_dupes / len(df) * 100, 2) if len(df) else 0,
            "sample_duplicate_indices": df.index[dup_mask].tolist()[:20],
        }
    )


@tool
def compute_statistics(session_id: str, columns: list[str] | None = None) -> dict:
    """Compute descriptive statistics (count, mean, std, min, quartiles,
    max) for numeric columns, and value counts (top categories) for
    categorical columns. Optionally restrict to a specific list of
    column names; if omitted, all columns are analyzed."""
    df = _get_df(session_id)
    if columns:
        df = df[[c for c in columns if c in df.columns]]

    numeric_df = df.select_dtypes(include=[np.number])
    categorical_df = df.select_dtypes(exclude=[np.number])

    numeric_stats = numeric_df.describe().T if not numeric_df.empty else pd.DataFrame()
    categorical_summary = {
        col: df[col].value_counts().head(5).to_dict() for col in categorical_df.columns
    }

    return to_jsonable(
        {
            "numeric_statistics": numeric_stats.reset_index().rename(columns={"index": "column"}),
            "categorical_top_values": categorical_summary,
        }
    )


@tool
def detect_outliers(session_id: str, columns: list[str] | None = None) -> dict:
    """Detect outliers in numeric columns using the IQR (interquartile
    range) method: a value is an outlier if it falls outside
    [Q1 - 1.5*IQR, Q3 + 1.5*IQR]. Returns outlier counts and bounds per
    column. Optionally restrict to a specific list of column names."""
    df = _get_df(session_id)
    numeric_df = df.select_dtypes(include=[np.number])
    if columns:
        numeric_df = numeric_df[[c for c in columns if c in numeric_df.columns]]

    report = {}
    for col in numeric_df.columns:
        series = numeric_df[col].dropna()
        if series.empty:
            continue
        q1, q3 = series.quantile(0.25), series.quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        outliers = series[(series < lower) | (series > upper)]
        report[col] = {
            "lower_bound": lower,
            "upper_bound": upper,
            "outlier_count": int(outliers.shape[0]),
            "outlier_pct": round(outliers.shape[0] / series.shape[0] * 100, 2),
        }
    return to_jsonable({"outlier_report": report})


@tool
def compute_correlations(session_id: str) -> dict:
    """Compute the Pearson correlation matrix between all numeric
    columns, and surface the top 5 strongest pairwise correlations
    (excluding self-correlation). Useful for spotting redundant
    features or interesting relationships."""
    df = _get_df(session_id)
    numeric_df = df.select_dtypes(include=[np.number])
    if numeric_df.shape[1] < 2:
        return {"message": "Fewer than 2 numeric columns; correlation not applicable."}

    corr = numeric_df.corr(numeric_only=True)
    pairs = (
        corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
        .stack()
        .rename("correlation")
        .reset_index()
    )
    pairs.columns = ["column_a", "column_b", "correlation"]
    top_pairs = pairs.reindex(pairs["correlation"].abs().sort_values(ascending=False).index).head(5)

    return to_jsonable(
        {
            "correlation_matrix": corr.reset_index().rename(columns={"index": "column"}),
            "top_correlated_pairs": top_pairs,
        }
    )


@tool
def analyze_column_distribution(session_id: str, column: str) -> dict:
    """Analyze the distribution of a single column in depth: for
    numeric columns, returns histogram bins and skewness; for
    categorical columns, returns full value counts and cardinality."""
    df = _get_df(session_id)
    if column not in df.columns:
        return {"error": f"Column '{column}' not found. Available: {list(df.columns)}"}

    series = df[column].dropna()
    if pd.api.types.is_numeric_dtype(series):
        counts, bin_edges = np.histogram(series, bins=10)
        return to_jsonable(
            {
                "type": "numeric",
                "skewness": series.skew(),
                "histogram_counts": counts,
                "histogram_bin_edges": bin_edges,
            }
        )
    else:
        return to_jsonable(
            {
                "type": "categorical",
                "cardinality": series.nunique(),
                "value_counts": series.value_counts().to_dict(),
            }
        )


# Tools bound onto the LLM inside app/agent/graph.py
ALL_TOOLS = [
    profile_dataset,
    detect_missing_values,
    detect_duplicates,
    compute_statistics,
    detect_outliers,
    compute_correlations,
    analyze_column_distribution,
]

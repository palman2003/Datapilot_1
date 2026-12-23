"""
Loads uploaded files (csv / xlsx / json / parquet) into a pandas DataFrame.
"""
from __future__ import annotations

import io
import os

import pandas as pd


SUPPORTED_EXTENSIONS = {".csv", ".tsv", ".xlsx", ".xls", ".json", ".parquet"}


def load_dataframe(filename: str, raw_bytes: bytes) -> pd.DataFrame:
    ext = os.path.splitext(filename)[1].lower()
    buf = io.BytesIO(raw_bytes)

    if ext == ".csv":
        return pd.read_csv(buf)
    if ext == ".tsv":
        return pd.read_csv(buf, sep="\t")
    if ext in (".xlsx", ".xls"):
        return pd.read_excel(buf)
    if ext == ".json":
        return pd.read_json(buf)
    if ext == ".parquet":
        return pd.read_parquet(buf)

    raise ValueError(
        f"Unsupported file type '{ext}'. Supported types: {sorted(SUPPORTED_EXTENSIONS)}"
    )

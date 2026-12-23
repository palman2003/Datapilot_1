"""
pandas/numpy objects (int64, Timestamp, NaN, DataFrame, Series ...) are not
natively JSON serializable. This helper recursively converts tool outputs
and API payloads into plain Python types before they hit json.dumps /
FastAPI's response encoder.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd


def to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple, set)):
        return [to_jsonable(v) for v in obj]
    if isinstance(obj, (pd.DataFrame,)):
        return to_jsonable(obj.to_dict(orient="records"))
    if isinstance(obj, (pd.Series,)):
        return to_jsonable(obj.to_dict())
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        f = float(obj)
        return None if math.isnan(f) or math.isinf(f) else f
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (np.ndarray,)):
        return to_jsonable(obj.tolist())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    return obj

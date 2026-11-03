import math
import numpy as np
import pandas as pd
from typing import Any

def clean_value(val: Any) -> Any:
    """Recursively clean numpy types, NaNs, and infinite values for JSON serialization."""
    if val is None:
        return None
    if isinstance(val, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(val)
    if isinstance(val, (np.floating, np.float64, np.float32, float)):
        if math.isnan(val) or np.isnan(val):
            return None
        if math.isinf(val) or np.isinf(val):
            return None
        return round(float(val), 6)
    if isinstance(val, (np.bool_, bool)):
        return bool(val)
    if isinstance(val, (pd.Timestamp, np.datetime64)):
        return str(val)
    if isinstance(val, np.ndarray):
        return [clean_value(x) for x in val.tolist()]
    if isinstance(val, list):
        return [clean_value(x) for x in val]
    if isinstance(val, tuple):
        return [clean_value(x) for x in val]
    if isinstance(val, dict):
        return {str(k): clean_value(v) for k, v in val.items()}
    if pd.isna(val):
        return None
    return val

def clean_dict(data: dict) -> dict:
    return clean_value(data)

import pandas as pd
import numpy as np
from typing import Dict, Any, Optional

def detect_problem_type(
    y: pd.Series,
    user_override: Optional[str] = None
) -> Dict[str, Any]:
    """
    Intelligently determines whether the target represents a classification
    or regression problem based on data types, unique values count, and distributions.
    """
    # Clean series of nulls for detection
    y_clean = y.dropna()
    total_count = len(y_clean)
    
    if total_count == 0:
        return {
            "problem_type": "classification",
            "subtype": "binary",
            "num_classes": 2,
            "classes": [0, 1],
            "distribution": {},
            "is_imbalanced": False,
            "recommended_primary_metric": "f1",
            "detection_reason": "Defaulted on empty series"
        }

    unique_vals = y_clean.unique()
    num_unique = len(unique_vals)
    dtype = y_clean.dtype

    # Check user override
    if user_override in ["classification", "regression"]:
        detected_type = user_override
        reason = f"Manually overridden by user as {user_override}."
    else:
        # Automatic heuristic
        if pd.api.types.is_bool_dtype(dtype) or pd.api.types.is_object_dtype(dtype) or pd.api.types.is_categorical_dtype(dtype):
            detected_type = "classification"
            reason = f"Target data type is '{dtype}' with {num_unique} discrete categories."
        elif pd.api.types.is_integer_dtype(dtype) or (pd.api.types.is_float_dtype(dtype) and (y_clean % 1 == 0).all()):
            # Target is integer-like
            if num_unique <= 20 or (num_unique / total_count < 0.05 and num_unique <= 30):
                detected_type = "classification"
                reason = f"Target contains {num_unique} distinct integer values, indicating discrete classes/categories."
            else:
                detected_type = "regression"
                reason = f"Target contains {num_unique} discrete numerical values spanning a wide range, indicating a continuous target."
        else:
            # Target is floating point
            if num_unique <= 10:
                detected_type = "classification"
                reason = f"Target contains only {num_unique} discrete numerical levels."
            else:
                detected_type = "regression"
                reason = f"Target is continuous numeric with {num_unique} unique floating-point values."

    # Compute detailed statistics
    if detected_type == "classification":
        subtype = "binary" if num_unique == 2 else ("multiclass" if num_unique > 2 else "single_class")
        value_counts = y_clean.value_counts()
        dist = {}
        for val, count in value_counts.items():
            dist[str(val)] = {
                "count": int(count),
                "percentage": round(float(count / total_count) * 100, 2)
            }
        
        # Check imbalance
        min_pct = min([v["percentage"] for v in dist.values()]) if dist else 50.0
        is_imbalanced = False
        if subtype == "binary" and min_pct < 25.0:
            is_imbalanced = True
        elif subtype == "multiclass" and min_pct < (100.0 / max(num_unique, 1)) * 0.4:
            is_imbalanced = True

        rec_metric = "f1" if is_imbalanced else "accuracy"

        return {
            "problem_type": "classification",
            "subtype": subtype,
            "num_classes": num_unique,
            "classes": [str(x) for x in unique_vals[:30]],
            "distribution": dist,
            "is_imbalanced": is_imbalanced,
            "recommended_primary_metric": rec_metric,
            "detection_reason": reason
        }
    else:
        # Regression stats
        y_float = y_clean.astype(float)
        mean_val = float(y_float.mean())
        std_val = float(y_float.std())
        skew_val = float(y_float.skew())
        
        return {
            "problem_type": "regression",
            "subtype": "continuous",
            "num_classes": None,
            "classes": None,
            "distribution": {
                "min": round(float(y_float.min()), 4),
                "max": round(float(y_float.max()), 4),
                "mean": round(mean_val, 4),
                "std": round(std_val, 4),
                "skewness": round(skew_val, 4)
            },
            "is_imbalanced": abs(skew_val) > 1.5,
            "recommended_primary_metric": "r2",
            "detection_reason": reason
        }

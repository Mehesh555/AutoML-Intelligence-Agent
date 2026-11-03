import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional, Tuple
from ..utils.serialization import clean_dict

def predict_single(
    estimator: Any,
    preprocessor: Any,
    input_data: Dict[str, Any],
    input_features: List[str],
    problem_type: str = "classification",
    class_labels: Optional[List[Any]] = None
) -> Dict[str, Any]:
    """
    Executes real-time single-row inference through the trained preprocessor and estimator.
    """
    # Create single-row DataFrame aligned with training input columns
    row_dict = {}
    for feat in input_features:
        row_dict[feat] = [input_data.get(feat, None)]

    df_single = pd.DataFrame(row_dict)
    
    # Transform using fitted preprocessor
    X_trans = preprocessor.transform(df_single)
    
    raw_pred = estimator.predict(X_trans)[0]
    
    # Handle classification probabilities
    probabilities = None
    confidence = None
    if problem_type == "classification" and hasattr(estimator, "predict_proba"):
        try:
            probs = estimator.predict_proba(X_trans)[0]
            labels = class_labels or [f"Class {i}" for i in range(len(probs))]
            probabilities = {
                str(labels[i]): round(float(probs[i]), 4)
                for i in range(len(probs))
            }
            confidence = round(float(np.max(probs)) * 100, 2)
        except Exception:
            pass

    prediction_value = raw_pred
    if isinstance(raw_pred, (np.floating, float)):
        prediction_value = round(float(raw_pred), 4)
    elif isinstance(raw_pred, (np.integer, int)):
        prediction_value = int(raw_pred)
    else:
        prediction_value = str(raw_pred)

    return clean_dict({
        "prediction": prediction_value,
        "problem_type": problem_type,
        "probabilities": probabilities,
        "confidence_percentage": confidence,
        "features_used": input_data
    })

def predict_batch(
    estimator: Any,
    preprocessor: Any,
    df_batch: pd.DataFrame,
    input_features: List[str],
    target_column_name: str = "target",
    problem_type: str = "classification",
    class_labels: Optional[List[Any]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """
    Executes batch inference on an uploaded evaluation dataset.
    Returns the enriched DataFrame with predictions and probabilities.
    """
    # Ensure all required features are present
    df_aligned = pd.DataFrame()
    for feat in input_features:
        if feat in df_batch.columns:
            df_aligned[feat] = df_batch[feat]
        else:
            df_aligned[feat] = np.nan

    X_trans = preprocessor.transform(df_aligned)
    predictions = estimator.predict(X_trans)

    result_df = df_batch.copy()
    result_df[f"Predicted_{target_column_name}"] = predictions

    probs_dict = None
    if problem_type == "classification" and hasattr(estimator, "predict_proba"):
        try:
            probs = estimator.predict_proba(X_trans)
            labels = class_labels or [f"Class_{i}" for i in range(probs.shape[1])]
            for i, lbl in enumerate(labels):
                result_df[f"Probability_{lbl}"] = np.round(probs[:, i], 4)
            result_df["Prediction_Confidence"] = np.round(np.max(probs, axis=1) * 100, 2)
        except Exception:
            pass

    summary = {
        "total_records": len(result_df),
        "prediction_column": f"Predicted_{target_column_name}",
        "sample_preview": result_df.head(10).to_dict(orient="records")
    }

    return result_df, clean_dict(summary)

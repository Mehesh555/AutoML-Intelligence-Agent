import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.inspection import permutation_importance
from ..utils.serialization import clean_dict

try:
    import shap
    HAS_SHAP = True
except ImportError:
    HAS_SHAP = False

def compute_feature_explainability(
    model: Any,
    X_test_trans: np.ndarray,
    y_test: np.ndarray,
    feature_names: List[str],
    problem_type: str = "classification"
) -> Dict[str, Any]:
    """
    Computes feature importance, permutation importance, and SHAP explanation values.
    Supports tree models, linear models, and any black-box model via permutation importance.
    """
    n_features = len(feature_names)
    importances = np.zeros(n_features)

    # 1. Native Feature Importances / Coefficients
    if hasattr(model, "feature_importances_"):
        importances = np.array(model.feature_importances_)
    elif hasattr(model, "coef_"):
        coef = model.coef_
        if coef.ndim > 1:
            importances = np.mean(np.abs(coef), axis=0)
        else:
            importances = np.abs(coef)
    
    # Normalize to sum = 1.0 if not empty
    if np.sum(importances) > 0:
        importances = importances / np.sum(importances)

    # 2. Permutation Importance (Model-agnostic on held-out test data)
    scoring = "f1_weighted" if problem_type == "classification" else "r2"
    try:
        perm_res = permutation_importance(
            model,
            X_test_trans,
            y_test,
            n_repeats=3,
            random_state=42,
            scoring=scoring
        )
        perm_mean = perm_res.importances_mean
        perm_std = perm_res.importances_std
    except Exception:
        perm_mean = importances
        perm_std = np.zeros(n_features)

    # 3. SHAP Values
    shap_summary = []
    if HAS_SHAP:
        try:
            # Sample up to 100 points for fast computation
            sample_size = min(100, len(X_test_trans))
            X_sample = X_test_trans[:sample_size]
            
            # Use appropriate explainer
            if hasattr(model, "feature_importances_"):
                explainer = shap.TreeExplainer(model)
                shap_vals = explainer.shap_values(X_sample)
            else:
                explainer = shap.LinearExplainer(model, X_sample)
                shap_vals = explainer.shap_values(X_sample)

            if isinstance(shap_vals, list):
                # For multiclass, take mean absolute values across classes
                mean_shap = np.mean([np.abs(sv) for sv in shap_vals], axis=0)
            elif isinstance(shap_vals, np.ndarray) and shap_vals.ndim == 3:
                mean_shap = np.mean(np.abs(shap_vals), axis=2)
            else:
                mean_shap = np.abs(shap_vals)

            mean_abs_shap = np.mean(mean_shap, axis=0)
            
            for i in range(min(n_features, len(mean_abs_shap))):
                shap_summary.append({
                    "feature": feature_names[i],
                    "mean_shap": round(float(mean_abs_shap[i]), 5)
                })
        except Exception:
            pass

    # Assemble ranked feature lists
    feature_rankings = []
    for i in range(n_features):
        feature_rankings.append({
            "feature": feature_names[i],
            "importance": round(float(importances[i]), 4),
            "perm_importance": round(float(perm_mean[i]), 4),
            "perm_std": round(float(perm_std[i]), 4)
        })

    # Sort descending by primary importance (or permutation importance if native was zero)
    feature_rankings.sort(
        key=lambda x: x["importance"] if x["importance"] > 0 else x["perm_importance"],
        reverse=True
    )

    top_features = feature_rankings[:15]

    return clean_dict({
        "ranked_features": top_features,
        "shap_values": sorted(shap_summary, key=lambda x: x["mean_shap"], reverse=True)[:15],
        "top_feature_name": top_features[0]["feature"] if top_features else "N/A"
    })

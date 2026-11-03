import math
import numpy as np
import pandas as pd
from typing import Dict, Any, List
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, balanced_accuracy_score, log_loss,
    confusion_matrix, roc_curve, precision_recall_curve,
    r2_score, mean_absolute_error, mean_squared_error, mean_absolute_percentage_error
)
from ..utils.serialization import clean_dict

def evaluate_classification_model(
    model: Any,
    X_test_trans: np.ndarray,
    y_test: np.ndarray,
    training_time_sec: float,
    cv_score: float,
    class_labels: List[Any]
) -> Dict[str, Any]:
    """
    Computes rigorous, calculated evaluation metrics for classification models.
    Never uses fake, hardcoded, or randomly generated numbers.
    """
    y_pred = model.predict(X_test_trans)
    
    # Calculate probabilities if supported
    has_proba = hasattr(model, "predict_proba")
    y_prob = None
    if has_proba:
        try:
            y_prob = model.predict_proba(X_test_trans)
        except Exception:
            has_proba = False

    acc = float(accuracy_score(y_test, y_pred))
    bal_acc = float(balanced_accuracy_score(y_test, y_pred))
    f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    prec_weighted = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    recall_weighted = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))

    # ROC AUC & Log Loss
    roc_auc_val = None
    log_loss_val = None
    num_classes = len(class_labels)

    if has_proba and y_prob is not None:
        try:
            if num_classes == 2:
                roc_auc_val = float(roc_auc_score(y_test, y_prob[:, 1]))
            else:
                roc_auc_val = float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="weighted"))
        except Exception:
            roc_auc_val = None

        try:
            log_loss_val = float(log_loss(y_test, y_prob))
        except Exception:
            log_loss_val = None

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred, labels=class_labels)
    cm_norm = cm.astype('float') / (cm.sum(axis=1)[:, np.newaxis] + 1e-9)

    # ROC Curve & PR Curve (For binary or OvR)
    roc_points = []
    pr_points = []
    if has_proba and num_classes == 2 and y_prob is not None:
        try:
            fpr, tpr, _ = roc_curve(y_test, y_prob[:, 1])
            # Downsample to 40 evenly spaced points for smooth charting
            indices = np.linspace(0, len(fpr) - 1, min(40, len(fpr)), dtype=int)
            roc_points = [{"fpr": round(float(fpr[i]), 4), "tpr": round(float(tpr[i]), 4)} for i in indices]

            precision, recall, _ = precision_recall_curve(y_test, y_prob[:, 1])
            pr_indices = np.linspace(0, len(precision) - 1, min(40, len(precision)), dtype=int)
            pr_points = [{"precision": round(float(precision[i]), 4), "recall": round(float(recall[i]), 4)} for i in pr_indices]
        except Exception:
            pass

    # Probability confidence distribution
    confidence_hist = []
    if has_proba and y_prob is not None:
        max_probs = np.max(y_prob, axis=1)
        bins = np.linspace(0.5, 1.0, 6)
        counts, _ = np.histogram(max_probs, bins=bins)
        for i in range(len(counts)):
            confidence_hist.append({
                "range": f"{round(bins[i]*100)}%-{round(bins[i+1]*100)}%",
                "count": int(counts[i])
            })

    # Per-class metrics
    class_metrics = []
    prec_per_class = precision_score(y_test, y_pred, labels=class_labels, average=None, zero_division=0)
    rec_per_class = recall_score(y_test, y_pred, labels=class_labels, average=None, zero_division=0)
    f1_per_class = f1_score(y_test, y_pred, labels=class_labels, average=None, zero_division=0)

    for i, lbl in enumerate(class_labels):
        sup = int(np.sum(y_test == lbl))
        class_metrics.append({
            "class_label": str(lbl),
            "precision": round(float(prec_per_class[i]), 4),
            "recall": round(float(rec_per_class[i]), 4),
            "f1": round(float(f1_per_class[i]), 4),
            "support": sup
        })

    return clean_dict({
        "accuracy": round(acc, 4),
        "f1_score": round(f1_weighted, 4),
        "f1_macro": round(f1_macro, 4),
        "precision": round(prec_weighted, 4),
        "recall": round(recall_weighted, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "roc_auc": round(roc_auc_val, 4) if roc_auc_val is not None else None,
        "log_loss": round(log_loss_val, 4) if log_loss_val is not None else None,
        "training_time": round(training_time_sec, 3),
        "cv_score": round(cv_score, 4),
        "confusion_matrix": {
            "labels": [str(x) for x in class_labels],
            "matrix": cm.tolist(),
            "normalized": [[round(float(v), 3) for v in row] for row in cm_norm.tolist()]
        },
        "roc_curve": roc_points,
        "pr_curve": pr_points,
        "confidence_distribution": confidence_hist,
        "class_breakdown": class_metrics
    })

def evaluate_regression_model(
    model: Any,
    X_test_trans: np.ndarray,
    y_test: np.ndarray,
    training_time_sec: float,
    cv_score: float,
    n_features: int
) -> Dict[str, Any]:
    """
    Computes rigorous, calculated evaluation metrics for continuous regression models.
    """
    y_pred = model.predict(X_test_trans)
    n_samples = len(y_test)

    r2 = float(r2_score(y_test, y_pred))
    # Adjusted R2
    if n_samples > n_features + 1:
        adj_r2 = 1.0 - ((1.0 - r2) * (n_samples - 1) / (n_samples - n_features - 1))
    else:
        adj_r2 = r2

    mae = float(mean_absolute_error(y_test, y_pred))
    mse = float(mean_squared_error(y_test, y_pred))
    rmse = float(math.sqrt(mse))

    # MAPE safe calculation
    try:
        # Filter near-zero values to prevent division by zero explode
        nonzero_mask = np.abs(y_test) > 1e-5
        if np.sum(nonzero_mask) > 0:
            mape = float(mean_absolute_percentage_error(y_test[nonzero_mask], y_pred[nonzero_mask])) * 100.0
        else:
            mape = None
    except Exception:
        mape = None

    residuals = y_test - y_pred

    # Scatter points of Actual vs Predicted (up to 120 points for fast, clean UI render)
    scatter_indices = np.linspace(0, n_samples - 1, min(120, n_samples), dtype=int)
    scatter_points = [
        {
            "actual": round(float(y_test[i]), 2),
            "predicted": round(float(y_pred[i]), 2),
            "residual": round(float(residuals[i]), 2)
        }
        for i in scatter_indices
    ]

    # Residuals histogram
    res_counts, res_bins = np.histogram(residuals, bins=10)
    residual_hist = [
        {
            "bin": f"{round(float(res_bins[i]), 1)} to {round(float(res_bins[i+1]), 1)}",
            "count": int(res_counts[i])
        }
        for i in range(len(res_counts))
    ]

    # Error quantiles
    abs_errors = np.abs(residuals)
    error_quantiles = {
        "median_error": round(float(np.median(abs_errors)), 3),
        "p90_error": round(float(np.percentile(abs_errors, 90)), 3),
        "p95_error": round(float(np.percentile(abs_errors, 95)), 3),
        "max_error": round(float(np.max(abs_errors)), 3)
    }

    return clean_dict({
        "r2_score": round(r2, 4),
        "adjusted_r2": round(adj_r2, 4),
        "mae": round(mae, 4),
        "mse": round(mse, 4),
        "rmse": round(rmse, 4),
        "mape": round(mape, 2) if mape is not None else None,
        "training_time": round(training_time_sec, 3),
        "cv_score": round(cv_score, 4),
        "scatter_points": scatter_points,
        "residual_distribution": residual_hist,
        "error_quantiles": error_quantiles
    })

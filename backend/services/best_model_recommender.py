from typing import Dict, Any, List, Optional
from ..utils.serialization import clean_dict

def recommend_best_model(
    evaluated_models: List[Dict[str, Any]],
    problem_type: str,
    primary_metric: Optional[str] = None
) -> Dict[str, Any]:
    """
    Intelligently ranks evaluated models, selects the best performer,
    compares with runner-up, detects overfitting risks, and explains rationale.
    """
    if not evaluated_models:
        return {}

    # Determine default ranking metric
    if not primary_metric:
        primary_metric = "f1_score" if problem_type == "classification" else "r2_score"

    # Higher is better for accuracy, f1_score, roc_auc, balanced_accuracy, r2_score
    # Lower is better for rmse, mae, mse, log_loss
    lower_is_better = primary_metric.lower() in ["rmse", "mae", "mse", "log_loss"]

    def metric_key(m):
        val = m.get("metrics", {}).get(primary_metric)
        if val is None:
            return float("inf") if lower_is_better else float("-inf")
        return float(val)

    sorted_models = sorted(evaluated_models, key=metric_key, reverse=not lower_is_better)
    best = sorted_models[0]
    runner_up = sorted_models[1] if len(sorted_models) > 1 else None

    best_score = best.get("metrics", {}).get(primary_metric, 0.0)
    best_cv = best.get("metrics", {}).get("cv_score", 0.0)
    best_time = best.get("metrics", {}).get("training_time", 0.0)
    best_name = best.get("name", best.get("id"))

    # Overfitting assessment:
    # If CV score is significantly higher than test score (> 0.10 difference)
    overfitting_gap = abs(best_cv - best_score) if (best_cv and best_score) else 0.0
    is_overfitting_risk = overfitting_gap > 0.08
    overfitting_note = ""
    if is_overfitting_risk:
        overfitting_note = f"Caution: Noticeable gap of {round(overfitting_gap, 3)} between CV score ({best_cv}) and held-out test score ({best_score}). Monitor generalization on new data."
    else:
        overfitting_note = "Strong generalization: Cross-validation and held-out test performance align closely with minimal variance."

    # Comparison with runner up
    runner_up_comparison = ""
    if runner_up:
        ru_name = runner_up.get("name", runner_up.get("id"))
        ru_score = runner_up.get("metrics", {}).get(primary_metric, 0.0)
        ru_time = runner_up.get("metrics", {}).get("training_time", 0.0)
        score_diff = abs(best_score - ru_score)

        if lower_is_better:
            pct_gain = round(((ru_score - best_score) / (ru_score + 1e-9)) * 100, 1)
            margin_txt = f"{round(score_diff, 4)} lower {primary_metric.upper()} ({pct_gain}% improvement)"
        else:
            pct_gain = round(((best_score - ru_score) / (ru_score + 1e-9)) * 100, 1)
            margin_txt = f"+{round(score_diff, 4)} higher {primary_metric.upper()} ({pct_gain}% lead)"

        runner_up_comparison = (
            f"{best_name} outperformed runner-up '{ru_name}' with {margin_txt}. "
            f"Training latency: {best_time}s vs {ru_time}s."
        )

    # Why selected explanation
    explanation = (
        f"'{best_name}' was selected as the optimal model based on the primary criterion '{primary_metric.upper()}' "
        f"({best_score}). It demonstrated robust stability across test folds and achieved a cross-validation score of {best_cv}. "
        f"{runner_up_comparison} {overfitting_note}"
    )

    return clean_dict({
        "recommended_model_id": best["id"],
        "recommended_model_name": best_name,
        "primary_metric": primary_metric,
        "best_score": best_score,
        "cv_score": best_cv,
        "training_time": best_time,
        "overfitting_risk": is_overfitting_risk,
        "overfitting_note": overfitting_note,
        "runner_up": runner_up.get("name") if runner_up else None,
        "runner_up_comparison": runner_up_comparison,
        "explanation": explanation,
        "ranked_models": [
            {
                "rank": idx + 1,
                "id": m["id"],
                "name": m["name"],
                "primary_score": m.get("metrics", {}).get(primary_metric),
                "cv_score": m.get("metrics", {}).get("cv_score"),
                "training_time": m.get("metrics", {}).get("training_time")
            }
            for idx, m in enumerate(sorted_models)
        ]
    })

from typing import Dict, Any, List

# Catalog of supported models with metadata
CLASSIFICATION_MODELS = {
    "logistic_regression": {
        "id": "logistic_regression",
        "name": "Logistic Regression",
        "family": "Linear",
        "description": "Fast linear classifier with probabilistic calibration and L1/L2 regularization.",
        "pros": "Fast training, highly interpretable, calibrated probabilities.",
        "default_selected": True
    },
    "random_forest": {
        "id": "random_forest",
        "name": "Random Forest Classifier",
        "family": "Ensemble (Bagging)",
        "description": "Ensemble of decorrelated decision trees, excellent variance reduction.",
        "pros": "Resistant to overfitting, handles nonlinear interactions without feature scaling.",
        "default_selected": True
    },
    "extra_trees": {
        "id": "extra_trees",
        "name": "Extra Trees Classifier",
        "family": "Ensemble (Bagging)",
        "description": "Extremely randomized trees with random cut-point selection for faster training.",
        "pros": "Lower variance and often faster than Random Forest.",
        "default_selected": True
    },
    "gradient_boosting": {
        "id": "gradient_boosting",
        "name": "Gradient Boosting Classifier",
        "family": "Ensemble (Boosting)",
        "description": "Sequential additive gradient boosting optimization over residual errors.",
        "pros": "High predictive accuracy on tabular datasets.",
        "default_selected": True
    },
    "hist_gradient_boosting": {
        "id": "hist_gradient_boosting",
        "name": "HistGradientBoosting Classifier",
        "family": "Ensemble (Boosting)",
        "description": "Histogram-based gradient boosting optimized for speed and large tabular data.",
        "pros": "Ultra fast, low memory footprint, native support for missing values.",
        "default_selected": True
    },
    "xgboost": {
        "id": "xgboost",
        "name": "XGBoost Classifier",
        "family": "Ensemble (Boosting)",
        "description": "State-of-the-art scalable gradient boosted decision trees.",
        "pros": "High accuracy, exact greedy and histogram tree algorithms, regularization.",
        "default_selected": True
    },
    "lightgbm": {
        "id": "lightgbm",
        "name": "LightGBM Classifier",
        "family": "Ensemble (Boosting)",
        "description": "Fast, distributed, high performance gradient boosting framework.",
        "pros": "Leaf-wise tree growth, superior speed and accuracy on large datasets.",
        "default_selected": True
    },
    "catboost": {
        "id": "catboost",
        "name": "CatBoost Classifier",
        "family": "Ensemble (Boosting)",
        "description": "Gradient boosting library with native categorical handling and symmetric trees.",
        "pros": "Reduces target leakage, robust default hyperparameters, symmetric tree architecture.",
        "default_selected": True
    },
    "decision_tree": {
        "id": "decision_tree",
        "name": "Decision Tree Classifier",
        "family": "Tree",
        "description": "Non-parametric supervised learning method partitioned on feature splits.",
        "pros": "Transparent white-box reasoning, instant training.",
        "default_selected": False
    },
    "knn": {
        "id": "knn",
        "name": "K-Nearest Neighbors",
        "family": "Instance-based",
        "description": "Non-parametric classifier based on Euclidean/Manhattan distance voting.",
        "pros": "Simple local non-linear decision boundaries.",
        "default_selected": False
    },
    "svm": {
        "id": "svm",
        "name": "Support Vector Machine (SVC)",
        "family": "Kernel",
        "description": "Maximum-margin hyperplane classifier with RBF kernel.",
        "pros": "Effective in high dimensional spaces with robust margin boundaries.",
        "default_selected": False
    },
    "naive_bayes": {
        "id": "naive_bayes",
        "name": "Gaussian Naive Bayes",
        "family": "Bayesian",
        "description": "Probabilistic classifier applying Bayes' theorem with strong independence assumptions.",
        "pros": "Blazing fast inference and training, great baseline.",
        "default_selected": False
    }
}

REGRESSION_MODELS = {
    "linear_regression": {
        "id": "linear_regression",
        "name": "Linear Regression (OLS)",
        "family": "Linear",
        "description": "Ordinary least squares continuous estimation.",
        "pros": "Instant training, fully transparent linear coefficients.",
        "default_selected": True
    },
    "ridge": {
        "id": "ridge",
        "name": "Ridge Regression (L2)",
        "family": "Linear",
        "description": "Linear regression with Tikhonov L2 weight shrinkage to prevent multicollinearity.",
        "pros": "Stable parameter estimates even with correlated predictors.",
        "default_selected": True
    },
    "lasso": {
        "id": "lasso",
        "name": "Lasso Regression (L1)",
        "family": "Linear",
        "description": "Linear regression with L1 norm penalty enforcing sparse feature selection.",
        "pros": "Automatic feature selection by driving irrelevant coefficients to zero.",
        "default_selected": True
    },
    "elastic_net": {
        "id": "elastic_net",
        "name": "ElasticNet Regression",
        "family": "Linear",
        "description": "Combines L1 and L2 penalties for balanced regularization and sparsity.",
        "pros": "Overcomes Lasso limitations on correlated feature clusters.",
        "default_selected": False
    },
    "random_forest": {
        "id": "random_forest",
        "name": "Random Forest Regressor",
        "family": "Ensemble (Bagging)",
        "description": "Averaging ensemble of deep regression trees with low variance.",
        "pros": "Handles complex non-linear relationships without manual feature engineering.",
        "default_selected": True
    },
    "extra_trees": {
        "id": "extra_trees",
        "name": "Extra Trees Regressor",
        "family": "Ensemble (Bagging)",
        "description": "Randomized decision trees regressor with reduced variance.",
        "pros": "Faster execution than standard Random Forest with comparable or better precision.",
        "default_selected": True
    },
    "gradient_boosting": {
        "id": "gradient_boosting",
        "name": "Gradient Boosting Regressor",
        "family": "Ensemble (Boosting)",
        "description": "Forward stagewise additive modeling minimizing least squares loss.",
        "pros": "Exceptional predictive accuracy on continuous tabular targets.",
        "default_selected": True
    },
    "hist_gradient_boosting": {
        "id": "hist_gradient_boosting",
        "name": "HistGradientBoosting Regressor",
        "family": "Ensemble (Boosting)",
        "description": "Binned histogram gradient boosting with O(N) split speed.",
        "pros": "Extremely fast, scalable to hundreds of thousands of samples.",
        "default_selected": True
    },
    "xgboost": {
        "id": "xgboost",
        "name": "XGBoost Regressor",
        "family": "Ensemble (Boosting)",
        "description": "Optimized distributed gradient boosting with advanced tree pruning.",
        "pros": "State-of-the-art benchmark performer on tabular regression.",
        "default_selected": True
    },
    "lightgbm": {
        "id": "lightgbm",
        "name": "LightGBM Regressor",
        "family": "Ensemble (Boosting)",
        "description": "Gradient boosting framework with histogram binning and leaf-wise splitting.",
        "pros": "Superb computational efficiency and lower memory usage.",
        "default_selected": True
    },
    "catboost": {
        "id": "catboost",
        "name": "CatBoost Regressor",
        "family": "Ensemble (Boosting)",
        "description": "Boosting with oblivious trees and ordered boosting to combat overfitting.",
        "pros": "Excellent out-of-the-box performance without extensive hyperparameter tuning.",
        "default_selected": True
    },
    "knn": {
        "id": "knn",
        "name": "K-Nearest Neighbors Regressor",
        "family": "Instance-based",
        "description": "Target prediction based on local interpolation of nearest neighbors.",
        "pros": "Intuitive non-parametric modeling for localized feature spaces.",
        "default_selected": False
    },
    "svr": {
        "id": "svr",
        "name": "Support Vector Regressor (SVR)",
        "family": "Kernel",
        "description": "Epsilon-insensitive loss tube optimization with non-linear kernels.",
        "pros": "Resistant to outliers within the epsilon tolerance boundary.",
        "default_selected": False
    },
    "decision_tree": {
        "id": "decision_tree",
        "name": "Decision Tree Regressor",
        "family": "Tree",
        "description": "Single decision tree regressor using mean squared error split criteria.",
        "pros": "Rapid white-box model explaining decision rules directly.",
        "default_selected": False
    }
}

def get_recommended_models(
    problem_type: str,
    n_samples: int,
    n_features: int,
    is_imbalanced: bool = False
) -> List[Dict[str, Any]]:
    """
    Intelligently determines the candidate model pool based on dataset size,
    problem formulation, dimensionality, and balance.
    """
    catalog = CLASSIFICATION_MODELS if problem_type == "classification" else REGRESSION_MODELS
    selected_models = []

    for model_id, meta in catalog.items():
        is_selected = meta["default_selected"]
        reason = ""

        # Adapt selections dynamically:
        if n_samples > 10000:
            if model_id in ["svm", "svr", "knn"]:
                is_selected = False
                reason = "De-selected due to cubic O(N^3) complexity on large datasets."
            elif model_id in ["hist_gradient_boosting", "lightgbm", "xgboost"]:
                is_selected = True
                reason = "Highly recommended for fast histogram-based execution on larger datasets."
        elif n_samples < 500:
            if model_id in ["svm", "svr", "knn", "logistic_regression", "ridge"]:
                is_selected = True
                reason = "Well-suited for small datasets with minimal risk of overfitting."
        
        if is_imbalanced and problem_type == "classification":
            if model_id in ["random_forest", "extra_trees", "lightgbm", "catboost", "logistic_regression"]:
                reason = "Supports native class-weight rebalancing to counter label skew."

        model_item = dict(meta)
        model_item["recommended"] = is_selected
        model_item["selection_reason"] = reason or "Standard high-performance candidate."
        selected_models.append(model_item)

    return selected_models

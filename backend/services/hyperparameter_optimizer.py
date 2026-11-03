import time
import numpy as np
import optuna
from typing import Dict, Any, Tuple
from sklearn.model_selection import cross_val_score, StratifiedKFold, KFold
from sklearn.linear_model import LogisticRegression, LinearRegression, Ridge, Lasso, ElasticNet
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestClassifier, RandomForestRegressor,
    ExtraTreesClassifier, ExtraTreesRegressor,
    GradientBoostingClassifier, GradientBoostingRegressor,
    HistGradientBoostingClassifier, HistGradientBoostingRegressor
)
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.svm import SVC, SVR
from sklearn.naive_bayes import GaussianNB

# Optional/External gradient boosting libraries with graceful fallbacks
try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    HAS_XGB = False

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:
    HAS_LGB = False

try:
    import catboost as cb
    HAS_CAT = True
except ImportError:
    HAS_CAT = False

optuna.logging.set_verbosity(optuna.logging.WARNING)

def build_base_estimator(
    model_id: str,
    problem_type: str,
    random_state: int = 42,
    params: Dict[str, Any] = None
):
    """Instantiates base machine learning algorithm with specified or default params."""
    params = params or {}
    
    if problem_type == "classification":
        if model_id == "logistic_regression":
            return LogisticRegression(
                max_iter=1000,
                random_state=random_state,
                C=params.get("C", 1.0),
                solver=params.get("solver", "lbfgs")
            )
        elif model_id == "decision_tree":
            return DecisionTreeClassifier(
                random_state=random_state,
                max_depth=params.get("max_depth", None),
                min_samples_split=params.get("min_samples_split", 2)
            )
        elif model_id == "random_forest":
            return RandomForestClassifier(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", None),
                min_samples_split=params.get("min_samples_split", 2)
            )
        elif model_id == "extra_trees":
            return ExtraTreesClassifier(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", None),
                min_samples_split=params.get("min_samples_split", 2)
            )
        elif model_id == "gradient_boosting":
            return GradientBoostingClassifier(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", 3)
            )
        elif model_id == "hist_gradient_boosting":
            return HistGradientBoostingClassifier(
                random_state=random_state,
                max_iter=params.get("max_iter", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", None)
            )
        elif model_id == "xgboost" and HAS_XGB:
            return xgb.XGBClassifier(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", 4),
                eval_metric="logloss",
                verbosity=0
            )
        elif model_id == "lightgbm" and HAS_LGB:
            return lgb.LGBMClassifier(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", -1),
                verbose=-1
            )
        elif model_id == "catboost" and HAS_CAT:
            return cb.CatBoostClassifier(
                random_state=random_state,
                iterations=params.get("iterations", 150),
                learning_rate=params.get("learning_rate", 0.08),
                depth=params.get("depth", 6),
                verbose=False
            )
        elif model_id == "knn":
            return KNeighborsClassifier(
                n_neighbors=params.get("n_neighbors", 5),
                weights=params.get("weights", "uniform")
            )
        elif model_id == "svm":
            return SVC(
                random_state=random_state,
                C=params.get("C", 1.0),
                kernel=params.get("kernel", "rbf"),
                probability=True
            )
        elif model_id == "naive_bayes":
            return GaussianNB()
        else:
            # Fallback to Random Forest
            return RandomForestClassifier(random_state=random_state, n_estimators=80, n_jobs=-1)

    else:
        # Regression
        if model_id == "linear_regression":
            return LinearRegression()
        elif model_id == "ridge":
            return Ridge(
                random_state=random_state,
                alpha=params.get("alpha", 1.0)
            )
        elif model_id == "lasso":
            return Lasso(
                random_state=random_state,
                alpha=params.get("alpha", 1.0)
            )
        elif model_id == "elastic_net":
            return ElasticNet(
                random_state=random_state,
                alpha=params.get("alpha", 1.0),
                l1_ratio=params.get("l1_ratio", 0.5)
            )
        elif model_id == "decision_tree":
            return DecisionTreeRegressor(
                random_state=random_state,
                max_depth=params.get("max_depth", None),
                min_samples_split=params.get("min_samples_split", 2)
            )
        elif model_id == "random_forest":
            return RandomForestRegressor(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", None),
                min_samples_split=params.get("min_samples_split", 2)
            )
        elif model_id == "extra_trees":
            return ExtraTreesRegressor(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                max_depth=params.get("max_depth", None),
                min_samples_split=params.get("min_samples_split", 2)
            )
        elif model_id == "gradient_boosting":
            return GradientBoostingRegressor(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", 3)
            )
        elif model_id == "hist_gradient_boosting":
            return HistGradientBoostingRegressor(
                random_state=random_state,
                max_iter=params.get("max_iter", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", None)
            )
        elif model_id == "xgboost" and HAS_XGB:
            return xgb.XGBRegressor(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", 4),
                verbosity=0
            )
        elif model_id == "lightgbm" and HAS_LGB:
            return lgb.LGBMRegressor(
                random_state=random_state,
                n_estimators=params.get("n_estimators", 100),
                learning_rate=params.get("learning_rate", 0.1),
                max_depth=params.get("max_depth", -1),
                verbose=-1
            )
        elif model_id == "catboost" and HAS_CAT:
            return cb.CatBoostRegressor(
                random_state=random_state,
                iterations=params.get("iterations", 150),
                learning_rate=params.get("learning_rate", 0.08),
                depth=params.get("depth", 6),
                verbose=False
            )
        elif model_id == "knn":
            return KNeighborsRegressor(
                n_neighbors=params.get("n_neighbors", 5),
                weights=params.get("weights", "uniform"),
                n_jobs=-1
            )
        elif model_id == "svr":
            return SVR(
                C=params.get("C", 1.0),
                kernel=params.get("kernel", "rbf")
            )
        else:
            return RandomForestRegressor(random_state=random_state, n_estimators=80, n_jobs=-1)

def optimize_hyperparameters(
    model_id: str,
    problem_type: str,
    X_train_trans: np.ndarray,
    y_train: np.ndarray,
    optimization_mode: str = "fast",
    cv_folds: int = 5,
    random_state: int = 42
) -> Tuple[Any, Dict[str, Any], float]:
    """
    Optimizes hyperparameters using Fast (sensible tuned defaults),
    Balanced (Optuna 8-10 trials), or Thorough (Optuna 20-25 trials).
    Returns (fitted_estimator, best_params, cv_score).
    """
    scoring = "f1_weighted" if problem_type == "classification" else "r2"
    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state) if problem_type == "classification" else KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)

    if optimization_mode == "fast" or model_id in ["naive_bayes", "linear_regression"]:
        estimator = build_base_estimator(model_id, problem_type, random_state)
        # Compute real cross validation score
        cv_scores = cross_val_score(estimator, X_train_trans, y_train, cv=cv, scoring=scoring)
        mean_cv = float(np.mean(cv_scores))
        estimator.fit(X_train_trans, y_train)
        
        # Extract default params
        best_params = {}
        for param in ["C", "alpha", "n_estimators", "max_depth", "learning_rate", "n_neighbors"]:
            if hasattr(estimator, param):
                best_params[param] = getattr(estimator, param)
        return estimator, best_params, round(mean_cv, 4)

    # Optuna search for Balanced / Thorough
    n_trials = 10 if optimization_mode == "balanced" else 22

    def objective(trial):
        params = {}
        if model_id in ["random_forest", "extra_trees"]:
            params["n_estimators"] = trial.suggest_int("n_estimators", 50, 200, step=25)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 20)
            params["min_samples_split"] = trial.suggest_int("min_samples_split", 2, 8)
        elif model_id in ["gradient_boosting", "xgboost", "lightgbm"]:
            params["n_estimators"] = trial.suggest_int("n_estimators", 50, 180, step=25)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.02, 0.25, log=True)
            params["max_depth"] = trial.suggest_int("max_depth", 3, 9)
        elif model_id == "catboost":
            params["iterations"] = trial.suggest_int("iterations", 80, 220, step=20)
            params["learning_rate"] = trial.suggest_float("learning_rate", 0.03, 0.2, log=True)
            params["depth"] = trial.suggest_int("depth", 4, 8)
        elif model_id in ["logistic_regression", "svm", "svr"]:
            params["C"] = trial.suggest_float("C", 0.01, 50.0, log=True)
        elif model_id in ["ridge", "lasso"]:
            params["alpha"] = trial.suggest_float("alpha", 0.01, 50.0, log=True)
        elif model_id == "knn":
            params["n_neighbors"] = trial.suggest_int("n_neighbors", 3, 15)
            params["weights"] = trial.suggest_categorical("weights", ["uniform", "distance"])
        elif model_id == "decision_tree":
            params["max_depth"] = trial.suggest_int("max_depth", 2, 16)

        model = build_base_estimator(model_id, problem_type, random_state, params)
        scores = cross_val_score(model, X_train_trans, y_train, cv=cv, scoring=scoring)
        return float(np.mean(scores))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials, timeout=30)

    best_params = study.best_params
    best_estimator = build_base_estimator(model_id, problem_type, random_state, best_params)
    best_estimator.fit(X_train_trans, y_train)
    best_cv_score = float(study.best_value)

    return best_estimator, best_params, round(best_cv_score, 4)

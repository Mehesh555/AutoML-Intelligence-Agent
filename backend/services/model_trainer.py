import time
import uuid
import threading
import numpy as np
import pandas as pd
from typing import Dict, Any, List, Optional
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

from .preprocessing_engine import (
    PreprocessingConfig,
    clean_and_prepare_dataset,
    build_preprocessing_pipeline
)
from .hyperparameter_optimizer import optimize_hyperparameters
from .evaluation_engine import evaluate_classification_model, evaluate_regression_model
from .explainability_engine import compute_feature_explainability
from .best_model_recommender import recommend_best_model
from ..utils.serialization import clean_dict

# In-memory training jobs repository
TRAINING_JOBS: Dict[str, Dict[str, Any]] = {}

def get_job(job_id: str) -> Optional[Dict[str, Any]]:
    return TRAINING_JOBS.get(job_id)

def cancel_job(job_id: str) -> bool:
    job = TRAINING_JOBS.get(job_id)
    if job and job["status"] in ["queued", "running"]:
        job["status"] = "cancelled"
        job["logs"].append(f"[{time.strftime('%H:%M:%S')}] Training cancelled by user.")
        return True
    return False

def run_training_pipeline_sync(
    job_id: str,
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
    selected_model_ids: List[str],
    optimization_mode: str = "fast",
    cv_folds: int = 5,
    preprocessing_config: Optional[PreprocessingConfig] = None
):
    """Executes the full automated machine learning pipeline synchronously."""
    job = TRAINING_JOBS[job_id]
    job["status"] = "running"
    config = preprocessing_config or PreprocessingConfig()

    def log(msg: str):
        timestamp = time.strftime("%H:%M:%S")
        job["logs"].append(f"[{timestamp}] {msg}")

    try:
        log(f"Starting AutoML pipeline for target '{target_column}' ({problem_type.upper()}).")
        log(f"Optimization mode: {optimization_mode.upper()} | Cross-validation: {cv_folds}-fold.")
        job["progress"] = 5

        # 1. Clean dataset (duplicates, constants, temporal features, outlier capping)
        X_clean, y_clean, clean_report = clean_and_prepare_dataset(df, target_column, config)
        job["clean_report"] = clean_report
        log(f"Dataset cleansed: {clean_report['clean_shape'][0]} rows, {clean_report['clean_shape'][1]-1} features.")
        job["progress"] = 15

        # Check for cancellation
        if job["status"] == "cancelled":
            return

        # 2. Held-out Train / Test Split
        stratify = y_clean if (problem_type == "classification" and y_clean.nunique() <= 20) else None
        try:
            X_train, X_test, y_train, y_test = train_test_split(
                X_clean, y_clean,
                test_size=0.2,
                random_state=42,
                stratify=stratify
            )
        except Exception:
            # Fallback to unstratified split if rare classes have < 2 samples
            X_train, X_test, y_train, y_test = train_test_split(
                X_clean, y_clean,
                test_size=0.2,
                random_state=42,
                stratify=None
            )
        log(f"Train/Test split completed: {len(X_train)} training samples, {len(X_test)} validation samples.")
        job["progress"] = 25

        # 3. Build & fit ColumnTransformer strictly on X_train (No Data Leakage!)
        preprocessor, feature_names, preproc_report = build_preprocessing_pipeline(
            X_train=X_train,
            y_train=y_train,
            config=config,
            problem_type=problem_type
        )
        job["preprocessing_report"] = preproc_report
        log(f"Preprocessing pipeline compiled: transformed into {len(feature_names)} numerical/encoded dimensions.")

        X_train_trans = preprocessor.transform(X_train)
        X_test_trans = preprocessor.transform(X_test)
        job["progress"] = 35

        # 4. Optional SMOTE for imbalanced classification strictly on training split
        if problem_type == "classification" and config.handle_imbalance:
            class_counts = pd.Series(y_train).value_counts()
            if len(class_counts) >= 2 and (min(class_counts) / max(class_counts)) < 0.35:
                try:
                    smote = SMOTE(random_state=42)
                    X_train_trans, y_train = smote.fit_resample(X_train_trans, y_train)
                    log(f"Applied SMOTE to training fold: synthetic oversampling balanced classes ({len(X_train_trans)} samples).")
                except Exception as e:
                    log(f"SMOTE skipped: {str(e)}")

        job["progress"] = 40

        # Class labels for classification
        class_labels = list(pd.Series(y_clean).unique()) if problem_type == "classification" else []

        # 5. Train each selected model
        total_models = len(selected_model_ids)
        trained_models = []

        for idx, model_id in enumerate(selected_model_ids):
            if job["status"] == "cancelled":
                log("Training cancelled by user.")
                return

            model_name = model_id.replace("_", " ").title()
            log(f"[{idx+1}/{total_models}] Optimizing and training {model_name}...")

            start_t = time.time()
            fitted_estimator, best_params, cv_score = optimize_hyperparameters(
                model_id=model_id,
                problem_type=problem_type,
                X_train_trans=X_train_trans,
                y_train=y_train,
                optimization_mode=optimization_mode,
                cv_folds=cv_folds,
                random_state=42
            )
            training_time = time.time() - start_t

            # Evaluation on held-out test data
            if problem_type == "classification":
                metrics = evaluate_classification_model(
                    model=fitted_estimator,
                    X_test_trans=X_test_trans,
                    y_test=y_test,
                    training_time_sec=training_time,
                    cv_score=cv_score,
                    class_labels=class_labels
                )
                primary_val = metrics["f1_score"]
                log(f"-> {model_name} completed in {round(training_time, 2)}s | Test F1: {primary_val} | CV: {cv_score}")
            else:
                metrics = evaluate_regression_model(
                    model=fitted_estimator,
                    X_test_trans=X_test_trans,
                    y_test=y_test,
                    training_time_sec=training_time,
                    cv_score=cv_score,
                    n_features=len(feature_names)
                )
                primary_val = metrics["r2_score"]
                log(f"-> {model_name} completed in {round(training_time, 2)}s | Test R2: {primary_val} | CV: {cv_score}")

            # Explainability
            explainability = compute_feature_explainability(
                model=fitted_estimator,
                X_test_trans=X_test_trans,
                y_test=y_test,
                feature_names=feature_names,
                problem_type=problem_type
            )

            # Store in job
            model_record = {
                "id": model_id,
                "name": model_name,
                "estimator": fitted_estimator,
                "hyperparameters": best_params,
                "metrics": metrics,
                "explainability": explainability,
                "training_time": round(training_time, 3),
                "cv_score": cv_score
            }
            trained_models.append(model_record)

            # Update progress
            progress_step = 40 + int(((idx + 1) / total_models) * 50)
            job["progress"] = min(progress_step, 90)

        # 6. Best model recommendation
        best_rec = recommend_best_model(
            evaluated_models=trained_models,
            problem_type=problem_type
        )
        job["recommendation"] = best_rec
        log(f"Best model recommended: '{best_rec.get('recommended_model_name')}' with score {best_rec.get('best_score')}.")

        # Store serializable outputs
        job["trained_models"] = trained_models
        job["preprocessor"] = preprocessor
        job["feature_names"] = feature_names
        job["target_column"] = target_column
        job["problem_type"] = problem_type
        job["input_features"] = [c for c in X_clean.columns]
        job["class_labels"] = [str(c) for c in class_labels]
        job["status"] = "completed"
        job["progress"] = 100
        log("AutoML training completed successfully!")

    except Exception as e:
        job["status"] = "failed"
        job["error"] = str(e)
        log(f"ERROR: {str(e)}")

def start_training_job_async(
    df: pd.DataFrame,
    target_column: str,
    problem_type: str,
    selected_model_ids: List[str],
    optimization_mode: str = "fast",
    cv_folds: int = 5,
    preprocessing_config: Optional[PreprocessingConfig] = None
) -> str:
    """Spawns asynchronous background thread for AutoML training job."""
    job_id = str(uuid.uuid4())
    TRAINING_JOBS[job_id] = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "logs": [f"[{time.strftime('%H:%M:%S')}] Job initialized with {len(selected_model_ids)} candidate models."],
        "trained_models": [],
        "recommendation": {},
        "created_at": time.time()
    }

    thread = threading.Thread(
        target=run_training_pipeline_sync,
        kwargs={
            "job_id": job_id,
            "df": df,
            "target_column": target_column,
            "problem_type": problem_type,
            "selected_model_ids": selected_model_ids,
            "optimization_mode": optimization_mode,
            "cv_folds": cv_folds,
            "preprocessing_config": preprocessing_config
        },
        daemon=True
    )
    thread.start()
    return job_id

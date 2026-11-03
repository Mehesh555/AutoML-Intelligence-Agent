from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

from .dataset_routes import DATASETS_CACHE
from ..services.model_selector import get_recommended_models
from ..services.model_trainer import (
    start_training_job_async,
    get_job,
    cancel_job
)
from ..services.preprocessing_engine import PreprocessingConfig
from ..utils.serialization import clean_dict

router = APIRouter(prefix="/api/models", tags=["training"])

class TrainRequest(BaseModel):
    dataset_id: str
    target_column: str
    problem_type: str = "classification"
    selected_models: List[str] = Field(default_factory=list)
    optimization_mode: str = "fast" # fast, balanced, thorough
    cv_folds: int = 5
    numerical_imputer: str = "median"
    categorical_imputer: str = "most_frequent"
    categorical_encoder: str = "onehot"
    scaler: str = "standard"
    outlier_strategy: str = "cap"
    handle_imbalance: bool = True
    excluded_features: List[str] = Field(default_factory=list)

@router.get("/catalog")
def get_catalog(
    problem_type: str = "classification",
    n_samples: int = 1000,
    n_features: int = 10,
    is_imbalanced: bool = False
):
    """Retrieves full algorithm catalog dynamically tailored to dataset size."""
    models = get_recommended_models(
        problem_type=problem_type,
        n_samples=n_samples,
        n_features=n_features,
        is_imbalanced=is_imbalanced
    )
    return {"models": models}

@router.post("/train")
def start_training(req: TrainRequest):
    """Triggers non-blocking AutoML training run in background executor."""
    df = DATASETS_CACHE.get(req.dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Dataset not found or session expired.")

    if req.target_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Target column '{req.target_column}' not found.")

    if not req.selected_models:
        raise HTTPException(status_code=400, detail="Must select at least one machine learning model to train.")

    preproc_cfg = PreprocessingConfig(
        numerical_imputer=req.numerical_imputer,
        categorical_imputer=req.categorical_imputer,
        categorical_encoder=req.categorical_encoder,
        scaler=req.scaler,
        outlier_strategy=req.outlier_strategy,
        handle_imbalance=req.handle_imbalance,
        excluded_features=req.excluded_features
    )

    job_id = start_training_job_async(
        df=df,
        target_column=req.target_column,
        problem_type=req.problem_type,
        selected_model_ids=req.selected_models,
        optimization_mode=req.optimization_mode,
        cv_folds=req.cv_folds,
        preprocessing_config=preproc_cfg
    )

    return {"job_id": job_id, "status": "queued"}

@router.get("/training/{job_id}/status")
def get_training_status(job_id: str):
    """Polls real-time training progress, logs, and evaluation metrics."""
    job = get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Training job not found.")

    # Return serializable snapshot
    sanitized_models = []
    for m in job.get("trained_models", []):
        sanitized_models.append({
            "id": m["id"],
            "name": m["name"],
            "hyperparameters": m["hyperparameters"],
            "metrics": m["metrics"],
            "explainability": m.get("explainability", {}),
            "training_time": m.get("training_time"),
            "cv_score": m.get("cv_score")
        })

    response = {
        "job_id": job["job_id"],
        "status": job["status"],
        "progress": job.get("progress", 0),
        "logs": job.get("logs", []),
        "recommendation": job.get("recommendation", {}),
        "clean_report": job.get("clean_report", {}),
        "preprocessing_report": job.get("preprocessing_report", {}),
        "feature_names": job.get("feature_names", []),
        "input_features": job.get("input_features", []),
        "target_column": job.get("target_column"),
        "problem_type": job.get("problem_type"),
        "trained_models": sanitized_models,
        "error": job.get("error")
    }

    return clean_dict(response)

@router.post("/training/{job_id}/cancel")
def abort_training_job(job_id: str):
    """Aborts an in-progress training job."""
    success = cancel_job(job_id)
    if not success:
        raise HTTPException(status_code=400, detail="Job cannot be cancelled or has already completed.")
    return {"message": "Job cancellation initiated."}

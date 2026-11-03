from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Dict, Any

from ..services.model_trainer import get_job
from ..services.model_registry import (
    save_model_package,
    list_registered_models,
    delete_registered_model,
    MODELS_DIR
)
from ..utils.serialization import clean_dict

router = APIRouter(prefix="/api/registry", tags=["registry"])

class SaveModelRequest(BaseModel):
    job_id: str
    model_id: str
    custom_name: str = None
    dataset_name: str = "Dataset"

@router.get("/models")
def get_saved_models():
    """Lists all saved models in persistent registry."""
    return {"models": list_registered_models()}

@router.post("/save")
def save_model(req: SaveModelRequest):
    """Packages and persists a trained model, pipeline, and schema into registry."""
    job = get_job(req.job_id)
    if job is None or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed training job not found.")

    model_entry = next((m for m in job.get("trained_models", []) if m["id"] == req.model_id), None)
    if model_entry is None:
        raise HTTPException(status_code=404, detail=f"Model '{req.model_id}' not found in job.")

    saved_meta = save_model_package(
        model_name=req.custom_name or model_entry["name"],
        algorithm_id=model_entry["id"],
        problem_type=job["problem_type"],
        dataset_name=req.dataset_name,
        target_column=job["target_column"],
        metrics=model_entry["metrics"],
        hyperparameters=model_entry["hyperparameters"],
        input_features=job["input_features"],
        class_labels=job.get("class_labels", []),
        preprocessor=job["preprocessor"],
        estimator=model_entry["estimator"]
    )

    return saved_meta

@router.delete("/{registry_id}")
def delete_model(registry_id: str):
    """Deletes a saved model package from disk."""
    success = delete_registered_model(registry_id)
    if not success:
        raise HTTPException(status_code=404, detail="Model package not found.")
    return {"message": "Model deleted successfully."}

@router.get("/download/{registry_id}")
def download_model_binary(registry_id: str):
    """Downloads deployable .joblib serialized model bundle."""
    file_path = MODELS_DIR / f"{registry_id}.joblib"
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Model file not found on disk.")
    return FileResponse(
        path=str(file_path),
        filename=f"{registry_id}.joblib",
        media_type="application/octet-stream"
    )

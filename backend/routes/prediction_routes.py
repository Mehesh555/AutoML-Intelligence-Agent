import uuid
import pandas as pd
from fastapi import APIRouter, HTTPException, UploadFile, File, Form
from pydantic import BaseModel
from typing import Dict, Any, Optional

from ..services.model_trainer import get_job
from ..services.prediction_engine import predict_single, predict_batch
from ..config import REPORTS_DIR
from ..utils.serialization import clean_dict

router = APIRouter(prefix="/api/models/predict", tags=["prediction"])

class SinglePredictRequest(BaseModel):
    job_id: str
    model_id: str
    feature_values: Dict[str, Any]

@router.post("/single")
def run_single_prediction(req: SinglePredictRequest):
    """Generates real-time single prediction and confidence score."""
    job = get_job(req.job_id)
    if job is None or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed training job not found.")

    # Find the requested model
    model_entry = next((m for m in job.get("trained_models", []) if m["id"] == req.model_id), None)
    if model_entry is None:
        raise HTTPException(status_code=404, detail=f"Model '{req.model_id}' not found in job.")

    estimator = model_entry["estimator"]
    preprocessor = job["preprocessor"]
    input_features = job["input_features"]
    problem_type = job["problem_type"]
    class_labels = job.get("class_labels", [])

    result = predict_single(
        estimator=estimator,
        preprocessor=preprocessor,
        input_data=req.feature_values,
        input_features=input_features,
        problem_type=problem_type,
        class_labels=class_labels
    )

    return result

@router.post("/batch")
async def run_batch_prediction(
    job_id: str = Form(...),
    model_id: str = Form(...),
    file: UploadFile = File(...)
):
    """Executes batch inference on an uploaded evaluation dataset file."""
    job = get_job(job_id)
    if job is None or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed training job not found.")

    model_entry = next((m for m in job.get("trained_models", []) if m["id"] == model_id), None)
    if model_entry is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found in job.")

    try:
        df_batch = pd.read_csv(file.file)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Failed to read CSV: {str(e)}")

    estimator = model_entry["estimator"]
    preprocessor = job["preprocessor"]
    input_features = job["input_features"]
    target_name = job.get("target_column", "target")
    problem_type = job["problem_type"]
    class_labels = job.get("class_labels", [])

    result_df, summary = predict_batch(
        estimator=estimator,
        preprocessor=preprocessor,
        df_batch=df_batch,
        input_features=input_features,
        target_column_name=target_name,
        problem_type=problem_type,
        class_labels=class_labels
    )

    # Save output CSV for download
    download_filename = f"Predictions_{uuid.uuid4().hex[:6]}.csv"
    save_path = REPORTS_DIR / download_filename
    result_df.to_csv(save_path, index=False)

    summary["download_filename"] = download_filename
    return summary

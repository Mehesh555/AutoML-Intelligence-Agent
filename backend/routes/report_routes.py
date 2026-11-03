import time
from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import Optional

from ..services.model_trainer import get_job
from ..services.report_generator import generate_pdf_report, generate_html_report
from ..config import REPORTS_DIR

router = APIRouter(prefix="/api/reports", tags=["reports"])

class ReportRequest(BaseModel):
    job_id: str
    format: str = "pdf" # pdf or html
    dataset_name: str = "Dataset"
    dq_score: Optional[float] = 95.0

@router.post("/generate")
def create_report(req: ReportRequest):
    """Generates an executive PDF or HTML ML summary report."""
    job = get_job(req.job_id)
    if job is None or job.get("status") != "completed":
        raise HTTPException(status_code=404, detail="Completed training job not found.")

    best_model = job.get("recommendation", {})
    all_models = job.get("trained_models", [])
    ranked_features = []
    
    # Extract ranked features from the best model or first model
    rec_id = best_model.get("recommended_model_id")
    best_entry = next((m for m in all_models if m["id"] == rec_id), all_models[0] if all_models else None)
    if best_entry and "explainability" in best_entry:
        ranked_features = best_entry["explainability"].get("ranked_features", [])

    clean_report = job.get("clean_report", {})
    preprocessing_report = job.get("preprocessing_report", {})
    target_column = job.get("target_column", "target")
    problem_type = job.get("problem_type", "classification")

    if req.format.lower() == "html":
        report_path = generate_html_report(
            dataset_name=req.dataset_name,
            target_column=target_column,
            problem_type=problem_type,
            dq_score=req.dq_score,
            clean_report=clean_report,
            preprocessing_report=preprocessing_report,
            best_model_info=best_model,
            all_models=all_models,
            ranked_features=ranked_features
        )
    else:
        report_path = generate_pdf_report(
            dataset_name=req.dataset_name,
            target_column=target_column,
            problem_type=problem_type,
            dq_score=req.dq_score,
            clean_report=clean_report,
            preprocessing_report=preprocessing_report,
            best_model_info=best_model,
            all_models=all_models,
            ranked_features=ranked_features
        )

    return {
        "filename": report_path.name,
        "format": req.format.lower(),
        "download_url": f"/api/reports/download/{report_path.name}"
    }

@router.get("/download/{filename}")
def download_report_file(filename: str):
    """Streams the generated PDF, HTML, or CSV report file."""
    file_path = REPORTS_DIR / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Requested report file not found.")

    media_type = "application/pdf" if filename.endswith(".pdf") else ("text/html" if filename.endswith(".html") else "text/csv")
    return FileResponse(
        path=str(file_path),
        filename=filename,
        media_type=media_type
    )

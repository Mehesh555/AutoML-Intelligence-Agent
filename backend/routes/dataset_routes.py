import os
import uuid
import json
import pandas as pd
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from typing import Optional

from ..config import UPLOADS_DIR, SAMPLE_DATASETS_DIR
from ..services.dataset_analyzer import analyze_dataset
from ..services.problem_detector import detect_problem_type
from ..utils.serialization import clean_dict

router = APIRouter(prefix="/api/datasets", tags=["datasets"])

# Global session cache
DATASETS_CACHE: dict[str, pd.DataFrame] = {}
ANALYSIS_CACHE: dict[str, dict] = {}

def load_file_to_df(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        # Auto-detect separator if needed
        try:
            return pd.read_csv(file_path)
        except Exception:
            return pd.read_csv(file_path, sep=None, engine='python')
    elif suffix in [".xlsx", ".xls"]:
        return pd.read_excel(file_path)
    elif suffix == ".json":
        return pd.read_json(file_path)
    else:
        raise ValueError(f"Unsupported file format: {suffix}")

@router.get("/samples")
def get_sample_datasets():
    """Returns the list of high-quality pre-packaged datasets."""
    samples = [
        {
            "id": "customer_churn",
            "name": "Customer Telecom Churn",
            "filename": "customer_churn.csv",
            "problem_type": "Classification (Binary)",
            "description": "Predict whether telecom customers will cancel their subscriptions based on demographics and usage patterns.",
            "records": 1000,
            "target": "Exited"
        },
        {
            "id": "house_prices",
            "name": "Residential Housing Prices",
            "filename": "house_prices.csv",
            "problem_type": "Regression",
            "description": "Predict market selling prices for residential properties based on architectural features and location.",
            "records": 800,
            "target": "SalePrice"
        },
        {
            "id": "heart_disease",
            "name": "Heart Disease Clinical Diagnosis",
            "filename": "heart_disease.csv",
            "problem_type": "Classification (Binary)",
            "description": "Clinical diagnostic markers to predict ischemic heart disease risk in patients.",
            "records": 600,
            "target": "HeartDisease"
        },
        {
            "id": "wine_quality",
            "name": "Wine Quality Chemistry",
            "filename": "wine_quality.csv",
            "problem_type": "Classification (Multiclass) / Regression",
            "description": "Physicochemical test parameters to determine wine quality grading.",
            "records": 700,
            "target": "Quality"
        }
    ]
    return {"samples": samples}

@router.post("/load-sample/{sample_id}")
def load_sample_dataset(sample_id: str):
    """Loads a pre-packaged sample dataset into active session."""
    sample_files = {
        "customer_churn": "customer_churn.csv",
        "house_prices": "house_prices.csv",
        "heart_disease": "heart_disease.csv",
        "wine_quality": "wine_quality.csv"
    }

    if sample_id not in sample_files:
        raise HTTPException(status_code=404, detail="Sample dataset not found.")

    file_path = SAMPLE_DATASETS_DIR / sample_files[sample_id]
    if not file_path.exists():
        raise HTTPException(status_code=404, detail="Sample dataset file missing on server.")

    df = pd.read_csv(file_path)
    dataset_id = f"sample_{sample_id}"
    DATASETS_CACHE[dataset_id] = df

    analysis = analyze_dataset(df, dataset_name=sample_id.replace("_", " ").title())
    ANALYSIS_CACHE[dataset_id] = analysis

    return {
        "dataset_id": dataset_id,
        "dataset_name": sample_id.replace("_", " ").title(),
        "analysis": analysis
    }

@router.post("/upload")
async def upload_dataset(file: UploadFile = File(...)):
    """Uploads CSV, Excel, or JSON files and triggers intelligent automated analysis."""
    suffix = Path(file.filename).suffix.lower()
    if suffix not in [".csv", ".xlsx", ".xls", ".json"]:
        raise HTTPException(status_code=400, detail="Invalid file type. Supported formats: CSV, Excel (.xlsx, .xls), JSON.")

    dataset_id = str(uuid.uuid4())[:8]
    save_path = UPLOADS_DIR / f"{dataset_id}_{file.filename}"

    with open(save_path, "wb") as f:
        content = await file.read()
        f.write(content)

    try:
        df = load_file_to_df(save_path)
    except Exception as e:
        if save_path.exists():
            save_path.unlink()
        raise HTTPException(status_code=400, detail=f"Failed to parse dataset file: {str(e)}")

    if df.empty or len(df.columns) < 2:
        raise HTTPException(status_code=400, detail="Dataset must contain at least 2 rows and 2 columns.")

    DATASETS_CACHE[dataset_id] = df
    analysis = analyze_dataset(df, dataset_name=file.filename)
    ANALYSIS_CACHE[dataset_id] = analysis

    return {
        "dataset_id": dataset_id,
        "dataset_name": file.filename,
        "analysis": analysis
    }

@router.get("/{dataset_id}/preview")
def get_dataset_preview(dataset_id: str, limit: int = 50, offset: int = 0):
    """Returns paginated tabular rows and column schemas."""
    df = DATASETS_CACHE.get(dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Dataset not found or session expired.")

    total_rows = len(df)
    page_df = df.iloc[offset : offset + limit]
    
    # Safe serialization
    records = []
    for row in page_df.to_dict(orient="records"):
        clean_row = {}
        for k, v in row.items():
            if pd.isna(v):
                clean_row[k] = None
            elif isinstance(v, (int, float, str, bool)):
                clean_row[k] = v
            else:
                clean_row[k] = str(v)
        records.append(clean_row)

    return clean_dict({
        "dataset_id": dataset_id,
        "total_rows": total_rows,
        "limit": limit,
        "offset": offset,
        "columns": list(df.columns),
        "data": records
    })

@router.get("/{dataset_id}/analysis")
def get_dataset_analysis(dataset_id: str):
    """Retrieves full cached statistical and structural analysis."""
    analysis = ANALYSIS_CACHE.get(dataset_id)
    if analysis is None:
        df = DATASETS_CACHE.get(dataset_id)
        if df is None:
            raise HTTPException(status_code=404, detail="Dataset not found.")
        analysis = analyze_dataset(df, dataset_name="Dataset")
        ANALYSIS_CACHE[dataset_id] = analysis
    return analysis

@router.post("/{dataset_id}/target")
def update_target_selection(
    dataset_id: str,
    target_column: str = Form(...),
    problem_type_override: Optional[str] = Form(None)
):
    """Allows user to select or override target column and problem formulation."""
    df = DATASETS_CACHE.get(dataset_id)
    if df is None:
        raise HTTPException(status_code=404, detail="Dataset not found.")

    if target_column not in df.columns:
        raise HTTPException(status_code=400, detail=f"Column '{target_column}' does not exist in dataset.")

    target_series = df[target_column]
    problem_info = detect_problem_type(target_series, user_override=problem_type_override)

    return clean_dict({
        "dataset_id": dataset_id,
        "target_column": target_column,
        "problem_details": problem_info
    })

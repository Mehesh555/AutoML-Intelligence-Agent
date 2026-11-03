import sys
import time
from pathlib import Path

base_dir = Path(r"C:\Users\mehes\.gemini\antigravity\scratch\automl-intelligence-agent")
sys.path.insert(0, str(base_dir))

import pandas as pd
from backend.services.dataset_analyzer import analyze_dataset
from backend.services.model_selector import get_recommended_models
from backend.services.model_trainer import run_training_pipeline_sync, TRAINING_JOBS
from backend.services.preprocessing_engine import PreprocessingConfig
from backend.services.prediction_engine import predict_single
from backend.services.model_registry import save_model_package, list_registered_models
from backend.services.report_generator import generate_pdf_report, generate_html_report

print("="*60, flush=True)
print("TESTING FULL AUTOML ENGINE PIPELINE DIRECTLY", flush=True)
print("="*60, flush=True)

# 1. Load sample dataset
churn_path = base_dir / "sample_datasets" / "customer_churn.csv"
df = pd.read_csv(churn_path)
print(f"[PASS] 1. Loaded customer_churn.csv ({len(df)} rows, {len(df.columns)} cols)", flush=True)

# 2. Analyze dataset
analysis = analyze_dataset(df, dataset_name="Customer Churn")
print(f"[PASS] 2. Dataset Analysis Complete:", flush=True)
print(f"       Quality Score: {analysis['data_quality_score']}/100", flush=True)
print(f"       Target: {analysis['default_target']} | Problem: {analysis['default_problem_type']}", flush=True)

# 3. Model selection catalog
catalog = get_recommended_models(
    problem_type=analysis['default_problem_type'],
    n_samples=analysis['rows'],
    n_features=analysis['columns_count'],
    is_imbalanced=analysis['problem_details']['is_imbalanced']
)
print(f"[PASS] 3. Algorithm Catalog generated with {len(catalog)} models.", flush=True)

# 4. Run Training Pipeline Sync
job_id = "test_job_123"
TRAINING_JOBS[job_id] = {
    "job_id": job_id,
    "status": "queued",
    "progress": 0,
    "logs": [],
    "trained_models": [],
    "recommendation": {}
}

selected_models = ["logistic_regression", "random_forest", "extra_trees", "hist_gradient_boosting"]
preproc_cfg = PreprocessingConfig(
    numerical_imputer="median",
    categorical_imputer="most_frequent",
    categorical_encoder="onehot",
    scaler="standard",
    outlier_strategy="cap",
    handle_imbalance=True,
    excluded_features=["CustomerID"]
)

print(f"[PASS] 4. Executing training for: {selected_models}...", flush=True)
t0 = time.time()
run_training_pipeline_sync(
    job_id=job_id,
    df=df,
    target_column=analysis["default_target"],
    problem_type=analysis["default_problem_type"],
    selected_model_ids=selected_models,
    optimization_mode="fast",
    cv_folds=3,
    preprocessing_config=preproc_cfg
)
total_t = time.time() - t0

job = TRAINING_JOBS[job_id]
assert job["status"] == "completed", f"Job failed: {job.get('error')}"
print(f"[PASS] 5. Training successfully completed in {round(total_t, 2)}s!", flush=True)

# 5. Check real evaluated metrics
trained = job["trained_models"]
rec = job["recommendation"]
print(f"       Winner: {rec['recommended_model_name']} (Score: {rec['best_score']})", flush=True)
for m in trained:
    met = m["metrics"]
    print(f"       - {m['name']}: F1={met['f1_score']} | Acc={met['accuracy']} | CV={m['cv_score']} | Time={m['training_time']}s", flush=True)

# 6. Single Prediction
best_entry = next(m for m in trained if m["id"] == rec["recommended_model_id"])
sample_input = {
    "CreditScore": 650,
    "Geography": "France",
    "Gender": "Female",
    "Age": 42,
    "Tenure": 5,
    "Balance": 75000.0,
    "NumOfProducts": 2,
    "HasCrCard": 1,
    "IsActiveMember": 0,
    "EstimatedSalary": 60000.0
}
pred_res = predict_single(
    estimator=best_entry["estimator"],
    preprocessor=job["preprocessor"],
    input_data=sample_input,
    input_features=job["input_features"],
    problem_type=job["problem_type"],
    class_labels=job["class_labels"]
)
print(f"[PASS] 6. Real-time Inference: Class={pred_res['prediction']} (Confidence: {pred_res['confidence_percentage']}%)", flush=True)

# 7. Model Registry
save_meta = save_model_package(
    model_name="Production_Churn_V1",
    algorithm_id=best_entry["id"],
    problem_type=job["problem_type"],
    dataset_name="Customer Churn",
    target_column=job["target_column"],
    metrics=best_entry["metrics"],
    hyperparameters=best_entry["hyperparameters"],
    input_features=job["input_features"],
    class_labels=job["class_labels"],
    preprocessor=job["preprocessor"],
    estimator=best_entry["estimator"]
)
print(f"[PASS] 7. Saved model bundle '{save_meta['model_name']}' to disk ({save_meta['file_size_kb']} KB)", flush=True)

reg_list = list_registered_models()
assert len(reg_list) > 0
print(f"       Registry contains {len(reg_list)} persistent package(s).", flush=True)

# 8. Report Generation
pdf_path = generate_pdf_report(
    dataset_name="Customer Churn",
    target_column=job["target_column"],
    problem_type=job["problem_type"],
    dq_score=analysis["data_quality_score"],
    clean_report=job["clean_report"],
    preprocessing_report=job["preprocessing_report"],
    best_model_info=rec,
    all_models=trained,
    ranked_features=best_entry["explainability"]["ranked_features"]
)
print(f"[PASS] 8. Generated PDF ML Report: {pdf_path.name} ({round(pdf_path.stat().st_size/1024, 1)} KB)", flush=True)

html_path = generate_html_report(
    dataset_name="Customer Churn",
    target_column=job["target_column"],
    problem_type=job["problem_type"],
    dq_score=analysis["data_quality_score"],
    clean_report=job["clean_report"],
    preprocessing_report=job["preprocessing_report"],
    best_model_info=rec,
    all_models=trained,
    ranked_features=best_entry["explainability"]["ranked_features"]
)
print(f"[PASS] 9. Generated HTML ML Report: {html_path.name} ({round(html_path.stat().st_size/1024, 1)} KB)", flush=True)

print("="*60, flush=True)
print("DIRECT AUTOML ENGINE TEST PASSED FLAWLESSLY!", flush=True)
print("="*60, flush=True)

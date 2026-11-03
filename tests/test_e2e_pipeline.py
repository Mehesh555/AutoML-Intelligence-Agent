import sys
import time
from pathlib import Path

# Ensure paths
base_dir = Path(r"C:\Users\mehes\.gemini\antigravity\scratch\automl-intelligence-agent")
sys.path.insert(0, str(base_dir))

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def log(msg):
    print(msg, flush=True)

log("="*60)
log("AUTOML INTELLIGENCE AGENT — END-TO-END PIPELINE TEST")
log("="*60)

# 1. Health check
res = client.get("/api/health")
assert res.status_code == 200, f"Health check failed: {res.text}"
log(f"[PASS] 1. API Health Check OK: {res.json()}")

# 2. Get samples
res = client.get("/api/datasets/samples")
assert res.status_code == 200, f"Get samples failed: {res.text}"
samples = res.json()["samples"]
assert len(samples) >= 4, "Expected at least 4 sample datasets"
log(f"[PASS] 2. Retrieved {len(samples)} pre-packaged benchmark datasets.")

# 3. Load Customer Churn (Classification)
res = client.post("/api/datasets/load-sample/customer_churn")
assert res.status_code == 200, f"Load sample failed: {res.text}"
churn_data = res.json()
dataset_id = churn_data["dataset_id"]
analysis = churn_data["analysis"]
log(f"[PASS] 3. Loaded '{churn_data['dataset_name']}' (ID: {dataset_id})")
log(f"       Rows: {analysis['rows']} | Columns: {analysis['columns_count']} | Quality Score: {analysis['data_quality_score']}/100")
log(f"       Target: {analysis['default_target']} | Detected Problem: {analysis['default_problem_type']}")

# 4. Fetch Model Catalog
res = client.get(f"/api/models/catalog?problem_type={analysis['default_problem_type']}&n_samples={analysis['rows']}&n_features={analysis['columns_count']}&is_imbalanced={analysis['problem_details']['is_imbalanced']}")
assert res.status_code == 200
catalog = res.json()["models"]
log(f"[PASS] 4. Model Catalog generated: {len(catalog)} candidate algorithms tailored to dataset.")

# 5. Start AutoML Training Job
selected_models = ["logistic_regression", "random_forest", "extra_trees", "hist_gradient_boosting"]
train_payload = {
    "dataset_id": dataset_id,
    "target_column": analysis["default_target"],
    "problem_type": analysis["default_problem_type"],
    "selected_models": selected_models,
    "optimization_mode": "fast",
    "cv_folds": 3,
    "numerical_imputer": "median",
    "categorical_imputer": "most_frequent",
    "categorical_encoder": "onehot",
    "scaler": "standard",
    "outlier_strategy": "cap",
    "handle_imbalance": True,
    "excluded_features": ["CustomerID"]
}

res = client.post("/api/models/train", json=train_payload)
assert res.status_code == 200, f"Train start failed: {res.text}"
job_id = res.json()["job_id"]
log(f"[PASS] 5. AutoML Training Job launched (Job ID: {job_id})")

# 6. Poll Training Progress
status_data = None
max_wait = 45
start_time = time.time()
while time.time() - start_time < max_wait:
    res = client.get(f"/api/models/training/{job_id}/status")
    assert res.status_code == 200
    status_data = res.json()
    st = status_data["status"]
    prog = status_data["progress"]
    log(f"       -> Training Status: {st} ({prog}%)")
    if st in ["completed", "failed", "cancelled"]:
        break
    time.sleep(1.0)

assert status_data["status"] == "completed", f"Job failed or timed out: {status_data}"
log(f"[PASS] 6. Background Training Completed! Trained {len(status_data['trained_models'])} models.")
rec = status_data["recommendation"]
log(f"       Best Recommended Model: {rec['recommended_model_name']} (Score: {rec['best_score']})")

# 7. Check Real Evaluation Metrics
for m in status_data["trained_models"]:
    met = m["metrics"]
    log(f"       - {m['name']}: F1={met['f1_score']} | Acc={met['accuracy']} | CV={m['cv_score']} | Latency={m['training_time']}s")
    assert met["f1_score"] is not None and met["f1_score"] > 0, "Real metric must be computed"

# 8. Test Single Prediction
first_model = status_data["trained_models"][0]
pred_payload = {
    "job_id": job_id,
    "model_id": first_model["id"],
    "feature_values": {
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
}
res = client.post("/api/models/predict/single", json=pred_payload)
assert res.status_code == 200, f"Predict failed: {res.text}"
pred_res = res.json()
log(f"[PASS] 7. Single-Record Prediction: Class={pred_res['prediction']} (Confidence: {pred_res['confidence_percentage']}%)")

# 9. Test Model Registry
save_payload = {
    "job_id": job_id,
    "model_id": rec["recommended_model_id"],
    "custom_name": "Production_Churn_V1",
    "dataset_name": "Customer Churn"
}
res = client.post("/api/registry/save", json=save_payload)
assert res.status_code == 200, f"Save to registry failed: {res.text}"
saved_meta = res.json()
reg_id = saved_meta["registry_id"]
log(f"[PASS] 8. Model saved to registry with ID: {reg_id} ({saved_meta['file_size_kb']} KB)")

res = client.get("/api/registry/models")
assert res.status_code == 200
reg_list = res.json()["models"]
assert any(m["registry_id"] == reg_id for m in reg_list), "Saved model must appear in registry list"
log(f"       Registry contains {len(reg_list)} deployable packages.")

# 10. Generate PDF & HTML Reports
res = client.post("/api/reports/generate", json={
    "job_id": job_id,
    "format": "pdf",
    "dataset_name": "Customer Churn",
    "dq_score": analysis["data_quality_score"]
})
assert res.status_code == 200, f"PDF report failed: {res.text}"
pdf_info = res.json()
log(f"[PASS] 9. PDF ML Report generated: {pdf_info['filename']}")

res = client.post("/api/reports/generate", json={
    "job_id": job_id,
    "format": "html",
    "dataset_name": "Customer Churn",
    "dq_score": analysis["data_quality_score"]
})
assert res.status_code == 200, f"HTML report failed: {res.text}"
html_info = res.json()
log(f"[PASS] 10. Standalone HTML Report generated: {html_info['filename']}")

# 11. Test Regression Problem with House Prices Dataset
res = client.post("/api/datasets/load-sample/house_prices")
assert res.status_code == 200
house_data = res.json()
house_id = house_data["dataset_id"]
house_analysis = house_data["analysis"]
assert house_analysis["default_problem_type"] == "regression", f"Expected regression, got {house_analysis['default_problem_type']}"
log(f"[PASS] 11. Loaded House Prices: Problem Type is correctly detected as '{house_analysis['default_problem_type']}'")

# Quick train regression
reg_payload = {
    "dataset_id": house_id,
    "target_column": house_analysis["default_target"],
    "problem_type": "regression",
    "selected_models": ["ridge", "random_forest"],
    "optimization_mode": "fast",
    "cv_folds": 3,
    "numerical_imputer": "median",
    "categorical_imputer": "most_frequent",
    "categorical_encoder": "onehot",
    "scaler": "standard",
    "outlier_strategy": "cap",
    "handle_imbalance": False,
    "excluded_features": ["PropertyID"]
}
res = client.post("/api/models/train", json=reg_payload)
assert res.status_code == 200
reg_job_id = res.json()["job_id"]

start_time = time.time()
while time.time() - start_time < 30:
    res = client.get(f"/api/models/training/{reg_job_id}/status")
    assert res.status_code == 200
    st_data = res.json()
    if st_data["status"] in ["completed", "failed", "cancelled"]:
        break
    time.sleep(1.0)

assert st_data["status"] == "completed", f"Regression job failed: {st_data}"
reg_rec = st_data["recommendation"]
log(f"[PASS] 12. Regression AutoML Completed! Best model: {reg_rec['recommended_model_name']} (R²: {reg_rec['best_score']})")

log("="*60)
log("ALL TESTS PASSED SUCCESSFULLY! FULL-STACK AUTOML IS OPERATIONAL.")
log("="*60)

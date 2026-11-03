import sys
sys.path.insert(0, r"C:\Users\mehes\.gemini\antigravity\scratch\automl-intelligence-agent")

print("1. Testing config...", flush=True)
import backend.config as cfg
print("2. Testing problem detector...", flush=True)
import backend.services.problem_detector as pdet
print("3. Testing dataset analyzer...", flush=True)
import backend.services.dataset_analyzer as da
print("4. Testing preprocessing...", flush=True)
import backend.services.preprocessing_engine as pe
print("5. Testing optimizer...", flush=True)
import backend.services.hyperparameter_optimizer as ho
print("6. Testing evaluation...", flush=True)
import backend.services.evaluation_engine as ee
print("7. Testing explainability...", flush=True)
import backend.services.explainability_engine as ex
print("8. Testing recommender...", flush=True)
import backend.services.best_model_recommender as bmr
print("9. Testing trainer...", flush=True)
import backend.services.model_trainer as mt
print("10. Testing prediction engine...", flush=True)
import backend.services.prediction_engine as pe_eng
print("11. Testing model registry...", flush=True)
import backend.services.model_registry as mr
print("12. Testing report generator...", flush=True)
import backend.services.report_generator as rg
print("13. Testing main app...", flush=True)
from backend.main import app
print("SUCCESS: All backend modules loaded properly!", flush=True)

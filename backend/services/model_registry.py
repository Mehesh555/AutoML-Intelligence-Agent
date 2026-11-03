import time
import uuid
import joblib
from pathlib import Path
from typing import Dict, Any, List, Optional
from ..config import MODELS_DIR
from ..utils.serialization import clean_dict

def save_model_package(
    model_name: str,
    algorithm_id: str,
    problem_type: str,
    dataset_name: str,
    target_column: str,
    metrics: Dict[str, Any],
    hyperparameters: Dict[str, Any],
    input_features: List[str],
    class_labels: List[Any],
    preprocessor: Any,
    estimator: Any
) -> Dict[str, Any]:
    """Saves a complete deployable model bundle containing estimator, pipeline, and schema."""
    registry_id = f"model_{uuid.uuid4().hex[:8]}"
    file_path = MODELS_DIR / f"{registry_id}.joblib"

    package = {
        "registry_id": registry_id,
        "model_name": model_name,
        "algorithm_id": algorithm_id,
        "problem_type": problem_type,
        "dataset_name": dataset_name,
        "target_column": target_column,
        "metrics": metrics,
        "hyperparameters": hyperparameters,
        "input_features": input_features,
        "class_labels": class_labels,
        "preprocessor": preprocessor,
        "estimator": estimator,
        "saved_at": time.strftime("%Y-%m-%d %H:%M:%S")
    }

    joblib.dump(package, file_path, compress=3)

    return clean_dict({
        "registry_id": registry_id,
        "model_name": model_name,
        "algorithm_id": algorithm_id,
        "problem_type": problem_type,
        "dataset_name": dataset_name,
        "target_column": target_column,
        "saved_at": package["saved_at"],
        "file_size_kb": round(file_path.stat().st_size / 1024, 1),
        "primary_metric_score": metrics.get("f1_score") or metrics.get("r2_score")
    })

def list_registered_models() -> List[Dict[str, Any]]:
    """Lists all saved models in the local model registry."""
    models = []
    for file_path in MODELS_DIR.glob("*.joblib"):
        try:
            # Load metadata package
            pkg = joblib.load(file_path)
            models.append({
                "registry_id": pkg.get("registry_id", file_path.stem),
                "model_name": pkg.get("model_name", file_path.stem),
                "algorithm_id": pkg.get("algorithm_id", "unknown"),
                "problem_type": pkg.get("problem_type", "unknown"),
                "dataset_name": pkg.get("dataset_name", "unknown"),
                "target_column": pkg.get("target_column", "target"),
                "saved_at": pkg.get("saved_at", time.ctime(file_path.stat().st_mtime)),
                "file_size_kb": round(file_path.stat().st_size / 1024, 1),
                "metrics": pkg.get("metrics", {}),
                "hyperparameters": pkg.get("hyperparameters", {})
            })
        except Exception:
            pass

    models.sort(key=lambda x: x["saved_at"], reverse=True)
    return clean_dict(models)

def load_registered_model(registry_id: str) -> Optional[Dict[str, Any]]:
    """Loads a full model bundle for prediction or inspection."""
    file_path = MODELS_DIR / f"{registry_id}.joblib"
    if not file_path.exists():
        return None
    return joblib.load(file_path)

def delete_registered_model(registry_id: str) -> bool:
    """Removes a model bundle from the registry."""
    file_path = MODELS_DIR / f"{registry_id}.joblib"
    if file_path.exists():
        file_path.unlink()
        return True
    return False

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
BACKEND_DIR = Path(__file__).resolve().parent

UPLOADS_DIR = BACKEND_DIR / "uploads"
MODELS_DIR = BACKEND_DIR / "models_storage"
REPORTS_DIR = BACKEND_DIR / "reports"
SAMPLE_DATASETS_DIR = BASE_DIR / "sample_datasets"
MPL_CACHE_DIR = BACKEND_DIR / "mpl_cache"

for directory in [UPLOADS_DIR, MODELS_DIR, REPORTS_DIR, SAMPLE_DATASETS_DIR, MPL_CACHE_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

os.environ["MPLCONFIGDIR"] = str(MPL_CACHE_DIR)
os.environ["LOKY_MAX_CPU_COUNT"] = "4"

MAX_UPLOAD_SIZE_BYTES = 100 * 1024 * 1024  # 100 MB
ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls", ".json"}

DEFAULT_RANDOM_STATE = 42
DEFAULT_TEST_SIZE = 0.2

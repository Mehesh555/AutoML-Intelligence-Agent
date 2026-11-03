import time
import threading
import urllib.request
import json
import uvicorn
from pathlib import Path
import sys

base_dir = Path(r"C:\Users\mehes\.gemini\antigravity\scratch\automl-intelligence-agent")
sys.path.insert(0, str(base_dir))

from backend.main import app

def run_server():
    config = uvicorn.Config(app, host="127.0.0.1", port=8899, log_level="warning")
    server = uvicorn.Server(config)
    server.run()

t = threading.Thread(target=run_server, daemon=True)
t.start()
time.sleep(3.0)

try:
    with urllib.request.urlopen("http://127.0.0.1:8899/api/health", timeout=5) as res:
        data = json.loads(res.read().decode())
        print("API HEALTH RESPONSE:", data)

    with urllib.request.urlopen("http://127.0.0.1:8899/api/datasets/samples", timeout=5) as res:
        samples = json.loads(res.read().decode())
        print(f"API SAMPLES: {len(samples['samples'])} benchmarks available")

    with urllib.request.urlopen("http://127.0.0.1:8899/", timeout=5) as res:
        html = res.read().decode()
        print("FRONTEND STATUS CODE:", res.status)
        print("HTML CONTAINS AUTOML TITLE:", "AutoML Intelligence Agent" in html)

    print("SERVER TEST SUCCEEDED 100%!")
except Exception as e:
    print("FAILED:", e)

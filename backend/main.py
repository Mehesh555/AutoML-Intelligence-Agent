import os
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pathlib import Path

from .routes.dataset_routes import router as dataset_router
from .routes.training_routes import router as training_router
from .routes.prediction_routes import router as prediction_router
from .routes.model_registry_routes import router as registry_router
from .routes.report_routes import router as report_router

app = FastAPI(
    title="AutoML Intelligence Agent API",
    description="Production-grade AI-powered Automated Machine Learning and Analytics Platform",
    version="1.0.0"
)

# Enable CORS for Vite frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register route modules
app.include_router(dataset_router)
app.include_router(training_router)
app.include_router(prediction_router)
app.include_router(registry_router)
app.include_router(report_router)

@app.get("/api/health")
def health_check():
    return {
        "status": "healthy",
        "service": "AutoML Intelligence Agent",
        "version": "1.0.0"
    }

# Mount static frontend build if present
DIST_DIR = (Path(__file__).resolve().parent.parent / "frontend" / "dist").resolve()
if DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=str(DIST_DIR / "assets")), name="assets")

    @app.get("/{full_path:path}")
    async def serve_frontend(full_path: str):
        if full_path == "api" or full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        file_path = (DIST_DIR / full_path).resolve()
        if DIST_DIR in file_path.parents and file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(DIST_DIR / "index.html")

if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port, reload=False)

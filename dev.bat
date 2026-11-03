@echo off
title AutoML Intelligence Agent (Development Mode)
echo =====================================================================
echo Starting Backend (FastAPI on :8000) and Frontend (Vite on :5173)
echo =====================================================================
echo.

set PATH=C:\Users\mehes\AppData\Local\Programs\nodejs;%PATH%

start "AutoML Backend (FastAPI)" cmd /k "cd /d %~dp0 && "C:\Users\mehes\AppData\Local\Programs\Python\Python311\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload"
start "AutoML Frontend (Vite)" cmd /k "cd /d %~dp0\frontend && npm run dev"

echo Backend: http://127.0.0.1:8000/docs
echo Frontend: http://127.0.0.1:5173/
echo.
pause

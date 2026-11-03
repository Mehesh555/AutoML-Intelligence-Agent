@echo off
title AutoML Intelligence Agent
echo =====================================================================
echo Starting AutoML Intelligence Agent (Unified Server)
echo =====================================================================
echo.
echo Application URL: http://127.0.0.1:8000
echo.

cd /d "%~dp0"
"C:\Users\mehes\AppData\Local\Programs\Python\Python311\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 8000 --reload
pause

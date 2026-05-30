@echo off
REM ────────────────────────────────────────────────────
REM start_rag_services.bat
REM Starts paper watcher and upload API in separate windows
REM ────────────────────────────────────────────────────

setlocal enabledelayedexpansion

REM Activate virtual environment
call D:\.venv312\Scripts\activate.bat

REM Change to the mcp directory
cd /d D:\mcp

echo ════════════════════════════════════════════════════
echo Starting RAG Paper Management System
echo ════════════════════════════════════════════════════
echo.

REM Start paper watcher in a new window
echo 🔍 Starting Paper Watcher...
start "Paper Watcher" cmd /k python paper_watcher.py watch

REM Wait a moment
timeout /t 2 /nobreak

REM Start upload API in a new window
echo 🚀 Starting Upload API (open http://localhost:8000)...
start "Upload API" cmd /k python upload_api.py

echo.
echo ════════════════════════════════════════════════════
echo ✅ Services started!
echo.
echo Paper Watcher: Monitoring D:\papers for new PDFs
echo Upload API: http://localhost:8000
echo.
echo Close the command windows to stop the services.
echo ════════════════════════════════════════════════════

@echo off
REM ────────────────────────────────────────────────────
REM setup_folders.bat
REM Create required folder structure for RAG Paper Manager
REM ────────────────────────────────────────────────────

echo Creating RAG Paper Manager folder structure...
echo.

REM Create papers directory structure
mkdir D:\papers\rag 2>nul
mkdir D:\papers\hallucination 2>nul
mkdir D:\papers\vector_db 2>nul
mkdir D:\papers\llm_general 2>nul
mkdir D:\papers\observability 2>nul
mkdir D:\papers\harness_eval 2>nul

echo ✅ Created: D:\papers\rag
echo ✅ Created: D:\papers\hallucination
echo ✅ Created: D:\papers\vector_db
echo ✅ Created: D:\papers\llm_general
echo ✅ Created: D:\papers\observability
echo ✅ Created: D:\papers\harness_eval

REM Create logs directory
mkdir D:\mcp\logs 2>nul
echo ✅ Created: D:\mcp\logs

REM Create UI directory
mkdir D:\mcp\upload_ui 2>nul
echo ✅ Created: D:\mcp\upload_ui

echo.
echo ✅ Folder structure ready!
echo.
echo Next steps:
echo 1. pip install watchdog fastapi uvicorn python-multipart
echo 2. python D:\mcp\verify_setup.py
echo 3. D:\mcp\start_rag_services.bat
echo 4. Open http://localhost:8000

#!/usr/bin/env python3
# verify_setup.py
# ────────────────────────────────────────────────────
# Verify RAG Paper Manager setup and dependencies
# ────────────────────────────────────────────────────

import sys
import subprocess
from pathlib import Path
from importlib import import_module

def check_module(name, import_name=None):
    """Check if a Python module is installed"""
    if import_name is None:
        import_name = name
    
    try:
        import_module(import_name)
        print(f"✅ {name}")
        return True
    except ImportError:
        print(f"❌ {name}")
        return False

def check_path(path, description):
    """Check if a path exists"""
    p = Path(path)
    if p.exists():
        print(f"✅ {description}: {path}")
        return True
    else:
        print(f"❌ {description}: {path}")
        return False

def main():
    print("════════════════════════════════════════════════════")
    print("RAG Paper Manager Setup Verification")
    print("════════════════════════════════════════════════════")
    print("")
    
    all_ok = True
    
    # Check Python version
    print("📌 Python Version:")
    print(f"   {sys.version.split()[0]}")
    if sys.version_info >= (3, 8):
        print("   ✅ Version OK")
    else:
        print("   ❌ Python 3.8+ required")
        all_ok = False
    print("")
    
    # Check required packages
    print("📦 Required Packages:")
    required = [
        ("watchdog", "watchdog"),
        ("fastapi", "fastapi"),
        ("uvicorn", "uvicorn"),
        ("fitz (PyMuPDF)", "fitz"),
        ("chromadb", "chromadb"),
        ("llama-index", "llama_index"),
        ("torch", "torch"),
    ]
    
    for name, import_name in required:
        if not check_module(name, import_name):
            all_ok = False
    print("")
    
    # Check paths
    print("📁 Directory Structure:")
    paths = [
        ("D:\\papers", "Papers root"),
        ("D:\\papers\\rag", "RAG folder"),
        ("D:\\papers\\hallucination", "Hallucination folder"),
        ("D:\\papers\\vector_db", "Vector DB folder"),
        ("D:\\chroma_db", "ChromaDB"),
        ("D:\\mcp", "MCP directory"),
        ("D:\\mcp\\logs", "Logs directory"),
    ]
    
    for path, desc in paths:
        if not check_path(path, desc):
            all_ok = False
    print("")
    
    # Check files
    print("📄 Required Files:")
    files = [
        ("D:\\mcp\\paper_watcher.py", "Paper Watcher"),
        ("D:\\mcp\\upload_api.py", "Upload API"),
        ("D:\\mcp\\upload_ui\\index.html", "Web UI"),
        ("D:\\mcp\\rag_mcp_server.py", "RAG MCP Server"),
    ]
    
    for path, desc in files:
        if not check_path(path, desc):
            all_ok = False
    print("")
    
    # Test imports
    print("🧪 Testing Critical Imports:")
    try:
        import chromadb
        print("✅ ChromaDB")
    except ImportError:
        print("❌ ChromaDB")
        all_ok = False
    
    try:
        from fastapi import FastAPI
        print("✅ FastAPI")
    except ImportError:
        print("❌ FastAPI")
        all_ok = False
    
    try:
        from watchdog.observers import Observer
        print("✅ Watchdog")
    except ImportError:
        print("❌ Watchdog")
        all_ok = False
    
    print("")
    
    # Summary
    print("════════════════════════════════════════════════════")
    if all_ok:
        print("✅ Setup verification complete!")
        print("")
        print("Next steps:")
        print("1. Run: D:\\mcp\\start_rag_services.bat")
        print("2. Open: http://localhost:8000")
        print("3. Upload PDFs or copy them to D:\\papers")
        return 0
    else:
        print("❌ Some checks failed")
        print("")
        print("To fix missing packages, run:")
        print("pip install watchdog fastapi uvicorn python-multipart")
        print("")
        print("To fix missing folders, create them manually:")
        print("mkdir D:\\papers\\{rag,hallucination,vector_db,llm_general,observability,harness_eval}")
        return 1

if __name__ == "__main__":
    sys.exit(main())

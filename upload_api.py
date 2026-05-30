# upload_api.py
# ────────────────────────────────────────────────────
# FastAPI server for uploading papers and triggering RAG indexing
# Provides REST API and serves the upload UI
# ────────────────────────────────────────────────────
import os
import json
import logging
from pathlib import Path
from typing import Optional
from datetime import datetime

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import uvicorn

from paper_watcher import (
    index_pdf, reindex_all, get_indexing_status,
    PAPERS_ROOT, TOPICS_TO_SHARDS
)

# ─── LOGGING ───────────────────────────────────
log_dir = "D:\\mcp\\logs"
os.makedirs(log_dir, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(
            os.path.join(log_dir, f"upload_api_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"),
            encoding="utf-8"
        ),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("upload_api")

# ─── FASTAPI APP ───────────────────────────────
app = FastAPI(
    title="RAG Paper Upload API",
    description="Upload papers and automatically trigger RAG indexing",
    version="1.0.0"
)

# Add CORS middleware for frontend access
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── STATIC FILES ───────────────────────────────
# The UI will be served from here
UI_DIR = Path("D:\\mcp\\upload_ui")
UI_DIR.mkdir(exist_ok=True)

# We'll serve the UI separately, but keep this ready
try:
    app.mount("/static", StaticFiles(directory=str(UI_DIR)), name="static")
except:
    log.warning("Could not mount static directory")


# ─── API ROUTES ───────────────────────────────
@app.get("/")
async def root():
    """Return the upload UI"""
    ui_file = UI_DIR / "index.html"
    if ui_file.exists():
        return FileResponse(ui_file)
    return {"message": "RAG Paper Upload API", "status": "ready"}


@app.get("/api/health")
async def health():
    """Health check"""
    return {
        "status": "healthy",
        "timestamp": datetime.now().isoformat()
    }


@app.get("/api/status")
async def status():
    """Get current indexing status"""
    try:
        status_info = get_indexing_status()
        return {
            "success": True,
            "data": status_info
        }
    except Exception as e:
        log.error(f"Status check failed: {e}")
        return {
            "success": False,
            "error": str(e)
        }


@app.get("/api/topics")
async def get_topics():
    """Get available topics/shards"""
    return {
        "topics": list(TOPICS_TO_SHARDS.keys()),
        "shards": list(set(TOPICS_TO_SHARDS.values()))
    }


@app.post("/api/upload")
async def upload_paper(
    file: UploadFile = File(...),
    topic: Optional[str] = None
):
    """
    Upload a paper PDF and index it
    
    - **file**: PDF file to upload
    - **topic**: Folder name (e.g., 'rag', 'hallucination') - auto-detected if omitted
    """
    
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="File must be a PDF")
    
    try:
        # Determine save location
        if topic and topic in TOPICS_TO_SHARDS:
            save_dir = PAPERS_ROOT / topic
        else:
            # Auto-detect or default to "rag"
            save_dir = PAPERS_ROOT / "rag"
        
        save_dir.mkdir(parents=True, exist_ok=True)
        
        # Save file
        file_path = save_dir / file.filename
        
        # Handle duplicate names
        if file_path.exists():
            name, ext = file.filename.rsplit(".", 1)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            file_path = save_dir / f"{name}_{timestamp}.{ext}"
        
        # Write file
        with open(file_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        log.info(f"Uploaded: {file_path} ({len(content)} bytes)")
        
        # Index immediately
        indexed = index_pdf(str(file_path), force=True)
        
        if indexed:
            return {
                "success": True,
                "message": f"Paper indexed successfully: {file.filename}",
                "file_path": str(file_path),
                "file_size": len(content),
                "indexed": True
            }
        else:
            return {
                "success": True,
                "message": f"Paper uploaded but indexing failed: {file.filename}",
                "file_path": str(file_path),
                "file_size": len(content),
                "indexed": False,
                "warning": "File may be corrupted or text extraction failed"
            }
    
    except Exception as e:
        log.error(f"Upload failed: {e}")
        raise HTTPException(status_code=500, detail=f"Upload failed: {str(e)}")


@app.post("/api/reindex")
async def reindex_papers(force: bool = False):
    """
    Reindex all papers in the papers folder
    
    - **force**: Force reindexing even if already indexed
    """
    try:
        log.info(f"Reindexing triggered (force={force})")
        results = reindex_all(force=force)
        
        return {
            "success": True,
            "message": "Reindexing completed",
            "results": results
        }
    
    except Exception as e:
        log.error(f"Reindexing failed: {e}")
        raise HTTPException(status_code=500, detail=f"Reindexing failed: {str(e)}")


@app.get("/api/papers")
async def list_papers():
    """List all papers in the papers folder"""
    try:
        papers_by_topic = {}
        
        for topic in TOPICS_TO_SHARDS.keys():
            topic_dir = PAPERS_ROOT / topic
            if topic_dir.exists():
                pdfs = list(topic_dir.glob("*.pdf"))
                papers_by_topic[topic] = [
                    {
                        "name": pdf.name,
                        "size": pdf.stat().st_size,
                        "modified": datetime.fromtimestamp(
                            pdf.stat().st_mtime
                        ).isoformat()
                    }
                    for pdf in pdfs
                ]
            else:
                papers_by_topic[topic] = []
        
        return {
            "success": True,
            "papers": papers_by_topic
        }
    
    except Exception as e:
        log.error(f"Failed to list papers: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to list papers: {str(e)}")


# ─── STARTUP/SHUTDOWN ───────────────────────────
@app.on_event("startup")
async def startup():
    log.info("Upload API starting...")
    log.info(f"Papers root: {PAPERS_ROOT}")
    log.info(f"Topics: {list(TOPICS_TO_SHARDS.keys())}")


@app.on_event("shutdown")
async def shutdown():
    log.info("Upload API shutting down...")


# ─── RUN ───────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("UPLOAD_API_PORT", "8000"))
    host = os.getenv("UPLOAD_API_HOST", "127.0.0.1")
    
    log.info(f"Starting API on {host}:{port}")
    
    uvicorn.run(
        app,
        host=host,
        port=port,
        log_level="info"
    )

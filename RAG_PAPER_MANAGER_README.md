# RAG Paper Management System

Automatically index papers from your `D:\papers` folder into your RAG system, with an optional upload UI.

## Features

✅ **Automatic Folder Monitoring** - Watches `D:\papers` for new PDFs and automatically indexes them
✅ **Web Upload UI** - Simple drag-and-drop interface to upload papers
✅ **Hot Reloading** - New papers are indexed immediately without restarting the RAG MCP server
✅ **Topic/Shard Organization** - Automatically routes papers to the correct shard based on folder
✅ **Duplicate Prevention** - Tracks indexed papers to avoid re-indexing
✅ **REST API** - Full API for programmatic access

## Architecture

```
┌─────────────────────────────────────────────────────┐
│  D:\papers\                                         │
│  ├── rag/                                          │
│  ├── hallucination/                                │
│  ├── vector_db/                                    │
│  ├── llm_general/                                  │
│  ├── observability/                                │
│  └── harness_eval/                                 │
└──────────────────────────────────────────────────────┘
         │
         ├─→ Paper Watcher (paper_watcher.py)
         │   • Watches for new/modified PDFs
         │   • Extracts text from PDFs
         │   • Creates embeddings
         │   • Indexes into ChromaDB
         │
         └─→ Upload API (upload_api.py)
             • REST API for uploads
             • Web UI (index.html)
             • Reindexing endpoint
             • Status monitoring

         ↓
     
    ChromaDB
    ├── shard_rag (chunks)
    ├── shard_hallucination
    ├── shard_vector_db
    ├── shard_llm
    ├── shard_observability
    └── shard_harness
    
         ↓
         
    RAG MCP Server (rag_mcp_server.py)
    • Queries the indexed papers
    • Returns scored, quality-gated answers
```

## Setup

### 1. Install Dependencies

The required packages should mostly be installed, but ensure watchdog and FastAPI are present:

```bash
pip install watchdog>=3.0.0 fastapi>=0.104.0 uvicorn>=0.24.0 python-multipart>=0.0.6
```

### 2. Folder Structure

Make sure your papers folder has this structure:

```
D:\papers\
├── metadata.json          # Existing metadata file
├── rag/                   # RAG papers
├── hallucination/         # Hallucination papers
├── vector_db/             # Vector DB papers
├── llm_general/           # General LLM papers
├── observability/         # Observability papers
└── harness_eval/          # Evaluation papers
```

If folders don't exist, they'll be created automatically.

### 3. Start the Services

Option A: **Use the batch file** (Windows)
```bash
D:\mcp\start_rag_services.bat
```

This opens two command windows:
- **Paper Watcher**: Monitors `D:\papers` for new PDFs
- **Upload API**: Serves the web UI at `http://localhost:8000`

Option B: **Manual startup**

Terminal 1 - Paper Watcher:
```bash
cd D:\mcp
python paper_watcher.py watch
```

Terminal 2 - Upload API:
```bash
cd D:\mcp
python upload_api.py
```

## Usage

### Method 1: Copy/Move PDFs to D:\papers

1. Simply copy or move PDF files into the appropriate folder:
   - `D:\papers\rag\` - RAG papers
   - `D:\papers\hallucination\` - Hallucination papers
   - etc.

2. The Paper Watcher will automatically detect and index them within seconds

3. Check the Paper Watcher logs to confirm indexing

### Method 2: Use the Web UI

1. Open `http://localhost:8000` in your browser

2. **Drag & Drop** or **Click to Upload**:
   - Drag PDF files onto the upload area, or
   - Click "Select Files" and choose PDFs

3. **Optionally** select a topic (e.g., "RAG", "Hallucination")
   - If not selected, files go to the default "rag" folder

4. Click **"Upload Selected Files"** to upload and index

5. Watch the activity log for confirmation

### Method 3: API Access

Upload a paper:
```bash
curl -F "file=@paper.pdf" -F "topic=rag" http://localhost:8000/api/upload
```

Reindex all papers:
```bash
curl -X POST http://localhost:8000/api/reindex
```

Get status:
```bash
curl http://localhost:8000/api/status
```

## Key Files

| File | Purpose |
|------|---------|
| `paper_watcher.py` | Monitors folder, extracts PDFs, indexes to ChromaDB |
| `upload_api.py` | FastAPI server with REST endpoints and web UI |
| `upload_ui/index.html` | Web interface for drag-drop uploads |
| `start_rag_services.bat` | Convenient batch file to start both services |
| `.indexed_papers.json` | Tracks which papers have been indexed (in D:\papers\) |

## Logs

Logs are stored in `D:\mcp\logs\`:
- `paper_watcher_*.log` - Paper watcher activity
- `upload_api_*.log` - Upload API activity
- `rag_mcp_*.log` - RAG MCP server activity

View recent logs:
```bash
Get-Content D:\mcp\logs\paper_watcher_*.log -Tail 50
```

## Topics/Shards

Papers are automatically routed to shards based on folder:

| Folder | Shard | Purpose |
|--------|-------|---------|
| `rag/` | `shard_rag` | RAG, retrieval, augmented generation papers |
| `hallucination/` | `shard_hallucination` | Hallucination, confabulation, faithfulness papers |
| `vector_db/` | `shard_vector_db` | Vector databases, embeddings, similarity search |
| `llm_general/` | `shard_llm` | LLM training, fine-tuning, transformers |
| `observability/` | `shard_observability` | Monitoring, tracing, performance evaluation |
| `harness_eval/` | `shard_harness` | Benchmarking, evaluation metrics, harness |

## Troubleshooting

### Papers not indexing?

1. Check the logs:
   ```bash
   Get-Content D:\mcp\logs\paper_watcher_*.log -Tail 50
   ```

2. Verify the PDF is valid:
   - Open it manually in a PDF reader
   - Ensure it has extractable text (not just images)

3. Check ChromaDB is running:
   - The CHROMA_PATH must exist: `D:\chroma_db\`

### Upload API not accessible?

1. Ensure it's running:
   ```bash
   curl http://localhost:8000/api/health
   ```

2. Check the port (default: 8000)
   - If 8000 is in use, set: `set UPLOAD_API_PORT=8001`

3. Check the logs:
   ```bash
   Get-Content D:\mcp\logs\upload_api_*.log -Tail 50
   ```

### Papers not showing in RAG queries?

1. Verify papers are indexed:
   ```
   http://localhost:8000/api/status
   ```

2. Check the shard is correct (should match your RAG query)

3. Restart the RAG MCP server so it reloads the indices

## Configuration

### Change Upload Port

Set before starting the API:
```bash
set UPLOAD_API_PORT=8001
python upload_api.py
```

Or in Python:
```python
import os
os.environ['UPLOAD_API_PORT'] = '8001'
```

### Change Chunk Size

In `paper_watcher.py`, modify the `SentenceSplitter`:
```python
splitter = SentenceSplitter(
    chunk_size=256,      # Smaller chunks = more specific
    chunk_overlap=25
)
```

### Monitor Different Folders

Modify `PAPERS_ROOT` in `paper_watcher.py`:
```python
PAPERS_ROOT = Path("D:\\papers")
```

## API Reference

### GET /api/health
Check if the API is running
```
Response: {"status": "healthy", "timestamp": "2026-05-26T..."}
```

### GET /api/status
Get current indexing status
```
Response: {
  "success": true,
  "data": {
    "papers_root": "D:\\papers",
    "tracked_papers": 42,
    "by_shard": {
      "shard_rag": 150,
      "shard_hallucination": 75,
      ...
    }
  }
}
```

### POST /api/upload
Upload and index a paper
```
Parameters:
  - file (multipart): PDF file
  - topic (optional): Folder name (rag, hallucination, etc.)

Response: {
  "success": true,
  "message": "Paper indexed successfully: filename.pdf",
  "file_path": "D:\\papers\\rag\\filename.pdf",
  "indexed": true
}
```

### POST /api/reindex
Reindex all papers
```
Parameters:
  - force (optional, default=false): Force reindex even if already indexed

Response: {
  "success": true,
  "results": {
    "total_indexed": 250,
    "by_shard": {
      "shard_rag": 100,
      ...
    }
  }
}
```

### GET /api/papers
List all papers in the folders
```
Response: {
  "success": true,
  "papers": {
    "rag": [
      {"name": "paper1.pdf", "size": 2048576, "modified": "2026-05-26T..."},
      ...
    ],
    ...
  }
}
```

### GET /api/topics
Get available topics
```
Response: {
  "topics": ["rag", "hallucination", "vector_db", ...],
  "shards": ["shard_rag", "shard_hallucination", ...]
}
```

## Integration with RAG MCP Server

The RAG MCP server automatically uses the indexed papers from ChromaDB. No code changes needed!

However, if you want to trigger a full reload of the indices:

1. Stop the RAG MCP server
2. Run the reindex:
   ```bash
   curl -X POST http://localhost:8000/api/reindex?force=true
   ```
3. Restart the RAG MCP server

## Performance Notes

- **Indexing speed**: ~1-2 papers per minute on a modern GPU (depends on paper length)
- **Memory usage**: ~4-8 GB for 1000+ papers depending on chunk overlap
- **Chunk size**: Default 512 tokens; reduce for longer papers, increase for short papers
- **Embeddings**: Uses OpenAI-compatible embedding from LM Studio (local)

## Future Enhancements

Potential additions:
- [ ] Auto-detect paper title/authors from PDF metadata
- [ ] Support for other formats (DOCX, TXT, EPUB)
- [ ] Bulk import from ArXiv
- [ ] Paper deduplication (hash-based)
- [ ] Custom chunk size per topic
- [ ] Scheduled reindexing
- [ ] Email alerts on indexing failures

## Support

For issues:
1. Check the logs in `D:\mcp\logs\`
2. Ensure ChromaDB is accessible
3. Verify the PDF is valid and has extractable text
4. Check that embeddings service is running (LM Studio)

---

**Created**: 2026-05-26
**Version**: 1.0.0

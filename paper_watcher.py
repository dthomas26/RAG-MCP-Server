# paper_watcher.py
# ────────────────────────────────────────────────────
# Watches D:\papers for new PDFs and indexes them into ChromaDB
# Supports both filesystem monitoring and API-triggered indexing
# ────────────────────────────────────────────────────
import os
import json
import logging
import asyncio
from pathlib import Path
from datetime import datetime
from typing import Optional, Dict, List
import hashlib

import chromadb
import fitz  # PyMuPDF
from llama_index.core import Settings, Document
from llama_index.core.node_parser import SentenceSplitter
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.core import VectorStoreIndex, StorageContext
from llama_index.embeddings.openai import OpenAIEmbedding
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# ─── LOGGING ───────────────────────────────────
log_dir = "D:\\mcp\\logs"
os.makedirs(log_dir, exist_ok=True)

log_file = os.path.join(log_dir, f"paper_watcher_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log")
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.FileHandler(log_file, encoding="utf-8"),
        logging.StreamHandler()
    ]
)
log = logging.getLogger("paper_watcher")

# ─── CONFIG ───────────────────────────────────
PAPERS_ROOT = Path("D:\\papers")
CHROMA_PATH = Path("D:\\chroma_db")
METADATA_FILE = PAPERS_ROOT / "metadata.json"
INDEXED_FILE = PAPERS_ROOT / ".indexed_papers.json"  # Track what's been indexed

TOPICS_TO_SHARDS = {
    "hallucination": "shard_hallucination",
    "harness_eval":  "shard_harness",
    "llm_general":   "shard_llm",
    "observability": "shard_observability",
    "rag":           "shard_rag",
    "vector_db":     "shard_vector_db"
}

# Settings
Settings.embed_model = OpenAIEmbedding(
    model_name="text-embedding-3-small",
    api_base="http://localhost:1234/v1",
    api_key="not-needed",
    device="cuda"
)

splitter = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=50
)

# ChromaDB client
chroma_client = chromadb.PersistentClient(path=str(CHROMA_PATH))


# ─── INDEXING STATE TRACKER ───────────────────
class IndexedPapersTracker:
    """Track which papers have been indexed to avoid duplicates"""
    
    def __init__(self, tracker_file: Path):
        self.file = tracker_file
        self.indexed = self._load()
    
    def _load(self) -> Dict:
        if self.file.exists():
            try:
                with open(self.file, "r") as f:
                    return json.load(f)
            except:
                return {}
        return {}
    
    def _save(self):
        with open(self.file, "w") as f:
            json.dump(self.indexed, f, indent=2)
    
    def get_hash(self, pdf_path: str) -> str:
        """Calculate SHA256 of a file"""
        sha = hashlib.sha256()
        with open(pdf_path, "rb") as f:
            for chunk in iter(lambda: f.read(4096), b""):
                sha.update(chunk)
        return sha.hexdigest()
    
    def is_indexed(self, pdf_path: str) -> bool:
        """Check if a PDF has already been indexed"""
        file_hash = self.get_hash(pdf_path)
        return pdf_path in self.indexed and self.indexed[pdf_path] == file_hash
    
    def mark_indexed(self, pdf_path: str):
        """Mark a PDF as indexed"""
        self.indexed[pdf_path] = self.get_hash(pdf_path)
        self._save()


tracker = IndexedPapersTracker(INDEXED_FILE)


# ─── PDF EXTRACTION ───────────────────────────
def extract_text_from_pdf(pdf_path: str) -> Optional[str]:
    """Extract clean text from PDF"""
    try:
        doc = fitz.open(pdf_path)
        text = ""
        for page in doc:
            text += page.get_text()
        doc.close()
        text = " ".join(text.split())  # Remove extra whitespace
        return text if len(text) > 100 else None
    except Exception as e:
        log.error(f"Failed to extract text from {pdf_path}: {e}")
        return None


# ─── METADATA EXTRACTION ───────────────────────
def infer_topic_and_shard(pdf_path: str) -> tuple:
    """Infer topic and shard from folder structure"""
    relative = Path(pdf_path).relative_to(PAPERS_ROOT)
    parts = relative.parts
    
    if len(parts) >= 2:
        folder = parts[0]
        if folder in TOPICS_TO_SHARDS:
            return folder, TOPICS_TO_SHARDS[folder]
    
    # Default to RAG if can't infer
    return "rag", "shard_rag"


def extract_metadata_from_filename(pdf_name: str) -> Dict:
    """Extract basic metadata from PDF filename"""
    # Assume format: {arxiv_id}.pdf
    base_name = Path(pdf_name).stem
    
    return {
        "paper_id": base_name,
        "title": base_name,  # Will be updated from metadata.json if exists
        "authors": [],
        "abstract": "",
    }


# ─── INDEXING ─────────────────────────────────
def index_pdf(pdf_path: str, force: bool = False) -> bool:
    """Index a single PDF into ChromaDB"""
    pdf_path = str(pdf_path)
    
    # Check if already indexed
    if not force and tracker.is_indexed(pdf_path):
        log.info(f"Already indexed: {pdf_path}")
        return False
    
    log.info(f"Indexing: {pdf_path}")
    
    # Extract text
    text = extract_text_from_pdf(pdf_path)
    if not text:
        log.warning(f"Could not extract text from {pdf_path}")
        return False
    
    # Infer topic and shard
    topic, shard = infer_topic_and_shard(pdf_path)
    
    # Get or load full metadata from metadata.json
    metadata = extract_metadata_from_filename(Path(pdf_path).name)
    
    try:
        with open(METADATA_FILE, "r") as f:
            all_metadata = json.load(f)
            for paper in all_metadata:
                if paper.get("paper_id") == metadata["paper_id"]:
                    metadata = paper
                    shard = paper.get("shard", shard)
                    break
    except:
        pass
    
    # Get or create collection
    collection = chroma_client.get_or_create_collection(
        name=shard,
        metadata={"hnsw:space": "cosine"}
    )
    
    # Create document
    doc = Document(
        text=text,
        metadata={
            "paper_id":   metadata.get("paper_id", ""),
            "title":      metadata.get("title", ""),
            "authors":    ", ".join(metadata.get("authors", [])[:3]),
            "published":  metadata.get("published", "")[:10] if metadata.get("published") else "",
            "topic":      topic,
            "shard":      shard,
            "arxiv_url":  metadata.get("arxiv_url", ""),
            "abstract":   metadata.get("abstract", "")[:500]
        }
    )
    
    # Build vector store and index
    try:
        vector_store = ChromaVectorStore(chroma_collection=collection)
        storage_context = StorageContext.from_defaults(vector_store=vector_store)
        
        index = VectorStoreIndex.from_documents(
            [doc],
            storage_context=storage_context,
            transformations=[splitter],
            show_progress=False
        )
        
        tracker.mark_indexed(pdf_path)
        log.info(f"✅ Indexed: {Path(pdf_path).name} → {shard}")
        return True
    
    except Exception as e:
        log.error(f"Failed to index {pdf_path}: {e}")
        return False


def index_folder(folder_path: str, force: bool = False) -> int:
    """Index all PDFs in a folder and subfolders"""
    folder_path = Path(folder_path)
    count = 0
    
    for pdf in folder_path.rglob("*.pdf"):
        if index_pdf(str(pdf), force=force):
            count += 1
    
    return count


# ─── FOLDER WATCHER ───────────────────────────
class PDFHandler(FileSystemEventHandler):
    """Watch for new/modified PDF files"""
    
    def on_created(self, event):
        if event.is_directory:
            return
        
        if event.src_path.lower().endswith(".pdf"):
            # Wait a moment for file to be fully written
            asyncio.run(asyncio.sleep(1))
            index_pdf(event.src_path)
    
    def on_modified(self, event):
        if event.is_directory:
            return
        
        if event.src_path.lower().endswith(".pdf"):
            # Re-index on modification
            index_pdf(event.src_path, force=True)


def start_watching(watch_path: str = None):
    """Start watching the papers folder"""
    if watch_path is None:
        watch_path = str(PAPERS_ROOT)
    
    log.info(f"Starting to watch: {watch_path}")
    
    observer = Observer()
    observer.schedule(PDFHandler(), watch_path, recursive=True)
    observer.start()
    
    try:
        while True:
            asyncio.run(asyncio.sleep(1))
    except KeyboardInterrupt:
        observer.stop()
    
    observer.join()


# ─── API-FRIENDLY FUNCTIONS ───────────────────
def reindex_all(force: bool = False) -> Dict:
    """Reindex all papers in the papers folder"""
    log.info(f"Reindexing all papers (force={force})...")
    
    results = {
        "total_indexed": 0,
        "by_shard": {},
        "errors": []
    }
    
    for topic, shard in TOPICS_TO_SHARDS.items():
        topic_path = PAPERS_ROOT / topic
        if not topic_path.exists():
            continue
        
        count = index_folder(str(topic_path), force=force)
        results["total_indexed"] += count
        results["by_shard"][shard] = count
        log.info(f"  {shard}: {count} papers indexed")
    
    log.info(f"Reindexing complete. Total: {results['total_indexed']}")
    return results


def get_indexing_status() -> Dict:
    """Get current indexing status"""
    status = {
        "papers_root": str(PAPERS_ROOT),
        "chroma_path": str(CHROMA_PATH),
        "tracked_papers": len(tracker.indexed),
        "by_shard": {}
    }
    
    # Count papers in each shard
    client = chromadb.PersistentClient(path=str(CHROMA_PATH))
    for shard in TOPICS_TO_SHARDS.values():
        try:
            col = client.get_collection(shard)
            status["by_shard"][shard] = col.count()
        except:
            status["by_shard"][shard] = 0
    
    return status


# ─── CLI ───────────────────────────────────────
if __name__ == "__main__":
    import sys
    
    if len(sys.argv) > 1:
        if sys.argv[1] == "watch":
            start_watching()
        elif sys.argv[1] == "index":
            path = sys.argv[2] if len(sys.argv) > 2 else str(PAPERS_ROOT)
            count = index_folder(path)
            print(f"Indexed {count} papers")
        elif sys.argv[1] == "status":
            status = get_indexing_status()
            print(json.dumps(status, indent=2))
    else:
        # Default: initial indexing
        print("Usage:")
        print("  python paper_watcher.py watch     - Start file watcher")
        print("  python paper_watcher.py index     - Index all papers")
        print("  python paper_watcher.py index <path> - Index specific folder")
        print("  python paper_watcher.py status    - Show indexing status")

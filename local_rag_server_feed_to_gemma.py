# roo_rag_bridge.py — FIXED VERSION
# Handles missing shards, empty DB, LM Studio not running

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import chromadb
import os
import torch
from llama_index.core import VectorStoreIndex, Settings
from llama_index.vector_stores.chroma import ChromaVectorStore
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.llms.openai_like import OpenAILike
from llama_index.embeddings.openai import OpenAIEmbedding

app = FastAPI(title="RAG Research Bridge")

# ── Config ────────────────────────────────────
CHROMA_PATH = "./chroma_db"
LM_STUDIO_URL = "http://localhost:1234/v1"
MODEL_NAME = "google/gemma-4-26b-a4b"  # Match LM Studio exactly

SHARDS = [
    "shard_rag", "shard_hallucination",
    "shard_vector_db", "shard_llm",
    "shard_observability", "shard_harness"
]

# ── Global state ──────────────────────────────
indices = {}
startup_errors = []

# ── Startup ───────────────────────────────────
@app.on_event("startup")
async def startup():
    print("\n🚀 Starting RAG Bridge...")

    # 1. Check ChromaDB path exists
    if not os.path.exists(CHROMA_PATH):
        msg = (f"❌ ChromaDB not found at {CHROMA_PATH}\n"
               f"   Run chroma_ingestion.py first!")
        startup_errors.append(msg)
        print(msg)
        return

    # 2. Load embeddings
    print("📦 Loading embedding model...")
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"   Using device: {device}")
        Settings.embed_model = OpenAIEmbedding(
    model_name="text-embedding-bge-large-en-v1.5",
    api_base="http://localhost:1234/v1",
    api_key="not-needed",
    device="cuda"
)
        print("✅ Embeddings loaded")
    except Exception as e:
        msg = f"❌ Embedding model failed: {e}"
        startup_errors.append(msg)
        print(msg)
        return

    # 3. Load LLM
    print("🤖 Connecting to LM Studio...")
    try:
        Settings.llm = OpenAILike(
            model=MODEL_NAME,
            api_base=LM_STUDIO_URL,
            api_key="not-needed",
            is_chat_model=True,
            timeout=60.0
        )
        print("✅ LM Studio connected")
    except Exception as e:
        msg = f"❌ LM Studio connection failed: {e}"
        startup_errors.append(msg)
        print(msg)

    # 4. Load ChromaDB shards
    print("📚 Loading ChromaDB shards...")
    try:
        chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
        existing = chroma_client.list_collections()
        existing_names = [c.name for c in existing]
        print(f"   Found collections: {existing_names}")

        for shard in SHARDS:
            if shard not in existing_names:
                print(f"   ⚠️  Skipping {shard} — not found in ChromaDB")
                continue
            try:
                col = chroma_client.get_collection(shard)
                count = col.count()
                vs = ChromaVectorStore(chroma_collection=col)
                indices[shard] = VectorStoreIndex.from_vector_store(vs)
                print(f"   ✅ {shard}: {count} chunks")
            except Exception as e:
                print(f"   ❌ Failed to load {shard}: {e}")

    except Exception as e:
        msg = f"❌ ChromaDB failed: {e}"
        startup_errors.append(msg)
        print(msg)

    print(f"\n✅ Ready! Loaded {len(indices)}/{len(SHARDS)} shards")
    if startup_errors:
        print(f"⚠️  Startup warnings: {startup_errors}")


# ── Health endpoint ───────────────────────────
@app.get("/health")
async def health():
    return {
        "status": "ok" if indices else "degraded",
        "shards_loaded": list(indices.keys()),
        "total_shards": len(indices),
        "chroma_path": CHROMA_PATH,
        "chroma_exists": os.path.exists(CHROMA_PATH),
        "lm_studio_url": LM_STUDIO_URL,
        "startup_errors": startup_errors,
        "gpu_available": torch.cuda.is_available(),
    }


# ── Debug endpoint — no LLM needed ───────────
@app.get("/debug")
async def debug():
    """
    Tests ChromaDB directly without LLM.
    Use this if /query is failing.
    """
    result = {
        "chroma_path_exists": os.path.exists(CHROMA_PATH),
        "loaded_shards": list(indices.keys()),
        "collections_in_db": [],
        "chunk_counts": {},
        "lm_studio_running": False,
        "gpu": torch.cuda.get_device_name(0)
                if torch.cuda.is_available() else "No GPU"
    }

    # Check ChromaDB
    if os.path.exists(CHROMA_PATH):
        try:
            client = chromadb.PersistentClient(path=CHROMA_PATH)
            cols = client.list_collections()
            result["collections_in_db"] = [c.name for c in cols]
            for col in cols:
                result["chunk_counts"][col.name] = col.count()
        except Exception as e:
            result["chroma_error"] = str(e)

    # Check LM Studio
    try:
        import requests
        r = requests.get(
            f"{LM_STUDIO_URL}/models",
            timeout=3
        )
        if r.status_code == 200:
            models = r.json()
            result["lm_studio_running"] = True
            result["lm_studio_models"] = models
    except Exception as e:
        result["lm_studio_error"] = str(e)

    return result


# ── Main query endpoint ───────────────────────
class QueryRequest(BaseModel):
    question: str
    shard: str = "all"
    top_k: int = 3

@app.post("/query")
async def query_papers(req: QueryRequest):

    # Guard: no shards loaded
    if not indices:
        raise HTTPException(
            status_code=503,
            detail={
                "error": "No shards loaded",
                "hint": (
                    "Run chroma_ingestion.py first, "
                    "then restart this server"
                ),
                "startup_errors": startup_errors
            }
        )

    # Which shards to search
    target = (list(indices.keys())
              if req.shard == "all"
              else [req.shard])

    # Guard: requested shard not available
    target = [s for s in target if s in indices]
    if not target:
        raise HTTPException(
            status_code=404,
            detail={
                "error": f"Shard '{req.shard}' not found",
                "available": list(indices.keys())
            }
        )

    results = []
    errors = []

    for shard_name in target:
        try:
            engine = indices[shard_name].as_query_engine(
                similarity_top_k=req.top_k
            )
            response = engine.query(req.question)
            results.append({
                "shard": shard_name,
                "answer": response.response,
                "sources": [
                    {
                        "title": n.metadata.get("title", ""),
                        "authors": n.metadata.get("authors", ""),
                        "published": n.metadata.get("published", ""),
                        "score": round(n.score or 0, 4),
                        "preview": n.text[:200]
                    }
                    for n in response.source_nodes
                ]
            })
        except Exception as e:
            errors.append({
                "shard": shard_name,
                "error": str(e)
            })

    return {
        "question": req.question,
        "shards_searched": target,
        "results": results,
        "errors": errors
    }
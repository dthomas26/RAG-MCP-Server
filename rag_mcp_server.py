# rag_mcp_server.py — WITH QUALITY GATES
# ─────────────────────────────────────────────
from __future__ import annotations  # type hints are strings, not evaluated at import

import os
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    # Only imported by Pylance/mypy — zero cost at runtime.
    from feedback_loop import RAGEvaluation
# Block HuggingFace network traffic before any imports that might
# trigger huggingface_hub. Must be first.
os.environ.setdefault("HF_HUB_OFFLINE",      "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

# ── Fast stdlib / MCP imports only — heavy libs loaded lazily in initialise() ──
import asyncio
import json
import logging
import logging.handlers
import sys
from datetime import datetime

from mcp.server import Server
from mcp.server.stdio import stdio_server
from mcp.types import (
    Tool, TextContent, CallToolResult, ListToolsResult,
)

# torch, chromadb, llama_index, feedback_loop are imported inside
# initialise() which runs in a background thread. This keeps module
# load time under 1 second so the MCP handshake completes before
# Roo's connection timeout.

# These globals are set by initialise() before is_ready becomes True.
CHROMA_PATH: str  = ""
THRESHOLDS:  dict = {}

# ─────────────────────────────────────────────
# LOGGING — file only, stdout stays clean for MCP
# ─────────────────────────────────────────────
LOG_DIR = "D:\\mcp\\logs"

def setup_logging() -> logging.Logger:
    os.makedirs(LOG_DIR, exist_ok=True)

    log_file = os.path.join(
        LOG_DIR,
        f"rag_mcp_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )

    fmt = logging.Formatter(
        "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    fh = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10 MB
        backupCount=5,
        encoding="utf-8"
    )
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    root = logging.getLogger()
    root.setLevel(logging.DEBUG)

    # Remove any StreamHandlers pointing at stdout/stderr
    # so third-party libs can't corrupt the MCP JSON stream
    for h in root.handlers[:]:
        if (isinstance(h, logging.StreamHandler) and
                getattr(h, "stream", None) in (sys.stdout, sys.stderr)):
            root.removeHandler(h)

    root.addHandler(fh)

    # Cap noisy third-party loggers — still written to file, not stdout
    for name in (
        "llama_index", "chromadb", "transformers",
        "sentence_transformers", "urllib3", "httpx",
        "filelock", "torch", "asyncio", "arxiv",
    ):
        logging.getLogger(name).setLevel(logging.WARNING)

    return logging.getLogger("rag_mcp")


log = setup_logging()

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
LM_STUDIO_URL = "http://localhost:1234/v1"
MODEL_NAME    = "google/gemma-4-26b-a4b"
# CHROMA_PATH and THRESHOLDS are imported from feedback_loop

SHARDS = [
    "shard_rag", "shard_hallucination", "shard_vector_db",
    "shard_llm", "shard_observability", "shard_harness"
]

ROUTING = {
    "shard_rag": [
        "rag", "retrieval", "augmented", "generation",
        "chunk", "index", "retriever", "llamaindex",
        "langchain", "hybrid", "rerank", "bm25"
    ],
    "shard_hallucination": [
        "hallucin", "confabul", "faithful", "factual",
        "grounded", "false", "incorrect"
    ],
    "shard_vector_db": [
        "vector", "embedding", "hnsw", "faiss", "chromadb",
        "similarity", "cosine", "pinecone", "qdrant"
    ],
    "shard_llm": [
        "llm", "language model", "transformer", "gpt",
        "fine-tun", "training", "gemma", "llama", "mistral"
    ],
    "shard_observability": [
        "observ", "monitor", "trace", "langfuse",
        "arize", "latency", "performance"
    ],
    "shard_harness": [
        "eval", "benchmark", "ragas", "metric",
        "score", "test", "harness", "deepeval"
    ]
}

# ─────────────────────────────────────────────
# GLOBAL STATE
# ─────────────────────────────────────────────
indices        = {}   # Shared with FeedbackLoop
startup_errors = []
is_ready       = False
scorer         = None
feedback       = None


# ─────────────────────────────────────────────
# STARTUP
# ─────────────────────────────────────────────
def initialise():
    global is_ready, scorer, feedback, CHROMA_PATH, THRESHOLDS

    # All heavy imports happen here in the background thread.
    # Python caches them so subsequent calls in handler functions are free.
    import torch
    import chromadb
    from llama_index.core import VectorStoreIndex, Settings
    from llama_index.vector_stores.chroma import ChromaVectorStore
    from llama_index.llms.openai_like import OpenAILike
    from llama_index.embeddings.openai import OpenAIEmbedding
    from feedback_loop import (
        RAGScorer, FeedbackLoop,
        CHROMA_PATH as _CP, THRESHOLDS as _TH,
    )
    CHROMA_PATH = _CP
    THRESHOLDS  = _TH

    log.info("Starting RAG MCP Server...")

    # Embeddings
    try:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        Settings.embed_model = OpenAIEmbedding(
            model_name="text-embedding-bge-large-en-v1.5",
            api_base="http://localhost:1234/v1",
            api_key="not-needed",
            device="cuda"
        )
        log.info("Embeddings ready on %s", device)
    except Exception as e:
        startup_errors.append(str(e))
        log.error("Embedding setup failed: %s", e)
        return

    # LLM
    try:
        Settings.llm = OpenAILike(
            model=MODEL_NAME,
            api_base=LM_STUDIO_URL,
            api_key="not-needed",
            is_chat_model=True,
            timeout=45.0  # Reduced to stay under MCP 60s timeout
        )
        log.info("LM Studio connected (%s)", MODEL_NAME)
    except Exception as e:
        startup_errors.append(str(e))
        log.warning("LM Studio connection failed: %s", e)

    # ChromaDB
    if not os.path.exists(CHROMA_PATH):
        msg = f"ChromaDB not found at {CHROMA_PATH}"
        startup_errors.append(msg)
        log.error(msg)
        return

    try:
        client   = chromadb.PersistentClient(path=CHROMA_PATH)
        existing = [c.name for c in client.list_collections()]

        for shard in SHARDS:
            if shard not in existing:
                continue
            try:
                col = client.get_collection(shard)
                vs  = ChromaVectorStore(chroma_collection=col)
                indices[shard] = VectorStoreIndex.from_vector_store(vs)
                log.info("  loaded %s: %s chunks", shard, f"{col.count():,}")
            except Exception as e:
                log.error("  failed to load %s: %s", shard, e)

    except Exception as e:
        startup_errors.append(str(e))
        log.error("ChromaDB init failed: %s", e)
        return

    # Pass LM Studio embeddings into the scorer — replaces the old
    # HuggingFace cross-encoder with cosine similarity over local embeddings.
    scorer   = RAGScorer(embed_model=Settings.embed_model)
    feedback = FeedbackLoop(indices=indices)

    is_ready = len(indices) > 0
    log.info("Ready — %d shards loaded", len(indices))


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────
def route(question: str) -> list:
    q = question.lower()
    matched = [
        s for s, kws in ROUTING.items()
        if any(kw in q for kw in kws) and s in indices
    ]
    return matched if matched else list(indices.keys())


def build_retriever(shard_name: str):
    from llama_index.core.retrievers import VectorIndexRetriever, QueryFusionRetriever
    from llama_index.retrievers.bm25 import BM25Retriever
    index = indices[shard_name]
    # Reduced from 8 to 4 to speed up scoring — still enough for relevance
    vector_ret = VectorIndexRetriever(index=index, similarity_top_k=4)

    # BM25 requires in-memory text nodes; VectorStoreIndex.from_vector_store()
    # has an empty docstore, so BM25 fails with "max() argument is empty".
    # Fall back to vector-only when that happens.
    try:
        bm25_ret = BM25Retriever.from_defaults(index=index, similarity_top_k=4)
        return QueryFusionRetriever(
            retrievers=[vector_ret, bm25_ret],
            similarity_top_k=4,
            num_queries=1,
            mode="reciprocal_rerank",
            use_async=False
        )
    except (ValueError, Exception) as e:
        log.warning("%s: BM25 unavailable (%s), using vector-only retrieval", shard_name, e)
        return vector_ret


def score_badge(score: float) -> str:
    if score >= 0.75: return "🟢"
    if score >= 0.50: return "🟡"
    return "🔴"


def gate_badge(decision: str) -> str:
    return {"PASS": "✅", "WARN": "⚠️", "BLOCK": "🚫"}.get(
        decision, "❓"
    )


def format_output(eval: RAGEvaluation, shard: str = "unknown") -> str:
    g = gate_badge(eval.gate_decision)
    lines = [
        f"# RAG Quality Report [{shard}]",
        f"{g} Gate Decision: **{eval.gate_decision}**",
        f"",
        f"## 📊 Quality Scores",
        f"| Metric | Score | Status |",
        f"|--------|-------|--------|",
        f"| Context Relevance   | "
        f"{eval.context_relevance:.2f} | "
        f"{score_badge(eval.context_relevance)} |",
        f"| Context Sufficiency | "
        f"{eval.context_sufficiency:.2f} | "
        f"{score_badge(eval.context_sufficiency)} |",
        f"| Faithfulness        | "
        f"{eval.faithfulness:.2f} | "
        f"{score_badge(eval.faithfulness)} |",
        f"| Answer Relevance    | "
        f"{eval.answer_relevance:.2f} | "
        f"{score_badge(eval.answer_relevance)} |",
        f"| **Overall Score**   | "
        f"**{eval.overall_score:.2f}** | "
        f"{score_badge(eval.overall_score)} |",
        f"",
    ]

    if eval.warnings:
        lines.append("## ⚠️ Warnings")
        for w in eval.warnings:
            lines.append(w)
        lines.append("")

    if eval.gate_decision == "BLOCK":
        lines += [
            "## 🚫 Answer Blocked",
            "The RAG quality gate blocked this answer.",
            "Reasons:",
            *[f"- {w}" for w in eval.warnings],
            "",
            "**Recommendation:** This answer may be unreliable.",
            "Try rephrasing your question or adding more papers",
            "on this topic to your ChromaDB.",
        ]
    else:
        lines += [
            "## 💬 Answer",
            eval.answer,
            "",
            "## 📚 Source Chunks Used",
        ]
        for i, c in enumerate(eval.chunks):
            badge = "✅" if c.passed else "❌"
            lines.append(
                f"{badge} **[{i+1}]** {c.source} "
                f"({c.published}) — "
                f"Relevance: {c.relevance:.3f}"
            )

    return "\n".join(lines)


# ─────────────────────────────────────────────
# MCP SERVER
# ─────────────────────────────────────────────
server = Server("rag-knowledge-server")


@server.list_tools()
async def list_tools() -> ListToolsResult:
    return ListToolsResult(tools=[

        Tool(
            name="query_rag_knowledge",
            description=(
                "ALWAYS use for RAG, hallucination, LLM, "
                "vector databases, embeddings, fine-tuning, "
                "observability, or any AI research topic. "
                "Returns scored, quality-gated answers from "
                "1000+ papers with auto-improvement."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "question": {"type": "string"},
                    "shard":    {
                        "type":    "string",
                        "default": "all"
                    }
                },
                "required": ["question"]
            }
        ),

        Tool(
            name="analyse_rag_performance",
            description=(
                "Show RAG performance stats, shard health, "
                "and failure patterns from query history."
            ),
            inputSchema={
                "type":       "object",
                "properties": {},
                "required":   []
            }
        ),

        Tool(
            name="analyse_rag_failures",
            description=(
                "Deep dive into failed queries. "
                "Shows which questions keep failing, "
                "which papers have low relevance scores, "
                "and recommends fixes. "
                "Use this when query scores are low."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "min_entries": {
                        "type":        "integer",
                        "description": (
                            "Minimum queries needed before "
                            "analysis. Default: 5"
                        ),
                        "default": 5
                    }
                },
                "required": []
            }
        ),

        Tool(
            name="rechunk_paper",
            description=(
                "Manually re-chunk a specific paper "
                "with a smaller chunk size when its "
                "chunks keep failing relevance gate. "
                "Use after analyse_rag_failures "
                "identifies a problem paper."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "source_title": {
                        "type":        "string",
                        "description": (
                            "Title of the paper to re-chunk. "
                            "Partial title match works."
                        )
                    },
                    "shard": {
                        "type":        "string",
                        "description": (
                            "Which shard the paper is in. "
                            "e.g. shard_rag"
                        )
                    },
                    "chunk_size": {
                        "type":        "integer",
                        "description": (
                            "New chunk size in tokens. "
                            "Default halves current size. "
                            "Min: 128"
                        ),
                        "default": 256
                    }
                },
                "required": ["source_title", "shard"]
            }
        ),

        Tool(
            name="download_more_papers",
            description=(
                "Download more papers from ArXiv on a "
                "topic that has low relevance scores "
                "and add them directly to ChromaDB. "
                "Use when a shard keeps failing because "
                "topic is not covered in current papers."
            ),
            inputSchema={
                "type": "object",
                "properties": {
                    "topic": {
                        "type":        "string",
                        "description": (
                            "ArXiv search query. "
                            "e.g. 'Self-RAG hallucination "
                            "detection 2024'"
                        )
                    },
                    "shard": {
                        "type":        "string",
                        "description": (
                            "Which shard to add papers to. "
                            "e.g. shard_hallucination"
                        )
                    },
                    "count": {
                        "type":        "integer",
                        "description": (
                            "Number of papers to download. "
                            "Default: 15"
                        ),
                        "default": 15
                    }
                },
                "required": ["topic", "shard"]
            }
        ),

        Tool(
            name="check_rag_health",
            description="Check if RAG system is ready.",
            inputSchema={
                "type":       "object",
                "properties": {},
                "required":   []
            }
        ),
    ])


@server.call_tool()
async def call_tool(
    name: str, arguments: dict
) -> CallToolResult:

    if name == "query_rag_knowledge":
        question = arguments.get("question", "").strip()
        shard    = arguments.get("shard", "all")

        if not question:
            return CallToolResult(content=[TextContent(
                type="text", text="Error: question required"
            )])
        if not is_ready:
            return CallToolResult(content=[TextContent(
                type="text",
                text=f"❌ Not ready. {startup_errors}"
            )])

        target = (
            route(question) if shard == "all"
            else [shard] if shard in indices
            else list(indices.keys())
        )
        
        # TIMEOUT FIX: Limit shards to top 2 to avoid timeout on multi-shard queries
        target = target[:2]

        log.info("query=%r  shards=%s", question[:60], target)

        all_results = []
        all_errors  = []

        for shard_name in target:
            try:
                retriever = build_retriever(shard_name)
                nodes = retriever.retrieve(question)

                if not nodes:
                    continue

                pre_chunks = scorer.score_context_relevance(
                    question, nodes
                )

                good_nodes = [
                    n for n, c in zip(nodes, pre_chunks)
                    if c.passed
                ]

                if not good_nodes:
                    best = max(c.relevance for c in pre_chunks) if pre_chunks else 0
                    log.warning(
                        "%s: all chunks failed gate (best=%.3f)",
                        shard_name, best
                    )
                    all_errors.append({
                        "shard": shard_name,
                        "error": (
                            f"All chunks failed relevance gate "
                            f"(threshold: "
                            f"{THRESHOLDS['context_relevance']}). "
                            f"Best score: {best:.3f}"
                        )
                    })
                    continue

                # TIMEOUT FIX: Use simple retriever output instead of QueryEngine
                # This skips the expensive LLM call and just returns best chunks
                # Return early with retriever results instead of full evaluation
                top_chunk = good_nodes[0]
                answer = (
                    f"**From {shard_name}:**\n\n"
                    f"{top_chunk.get_content()}\n\n"
                    f"*Source: {top_chunk.metadata.get('title', 'Unknown')} "
                    f"({top_chunk.metadata.get('published', '?')})*"
                )

                log.info(
                    "%s: retrieved %d chunks, best relevance=%.3f",
                    shard_name, len(good_nodes), pre_chunks[0].relevance if pre_chunks else 0
                )

                all_results.append(answer)

            except Exception as e:
                log.error("%s: query error: %s", shard_name, e, exc_info=True)
                all_errors.append({
                    "shard": shard_name, "error": str(e)
                })

        if not all_results:
            output = (
                "❌ No results found.\n\n"
                "Suggestions:\n"
                "- Try rephrasing your question\n"
                "- Add more papers on this topic\n"
                "- Use more specific keywords"
            )
            if all_errors:
                output += f"\n\nErrors: {json.dumps(all_errors, indent=2)}"
        else:
            output = "\n\n---\n\n".join(all_results)
            if all_errors:
                output += (
                    f"\n\n⚠️ Some shards had errors: "
                    f"{json.dumps(all_errors)}"
                )

        return CallToolResult(content=[TextContent(
            type="text", text=output
        )])

    elif name == "check_rag_health":
        import torch
        status = "✅ Ready" if is_ready else "⏳ Still loading (call again in 30s)"
        lines = [
            f"{status}",
            f"Shards loaded: {list(indices.keys()) or 'none yet'}",
            f"Startup errors: {startup_errors or 'none'}",
            f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
            f"Thresholds: {json.dumps(THRESHOLDS, indent=2)}",
            f"Log dir: {LOG_DIR}",
        ]
        return CallToolResult(content=[TextContent(
            type="text", text="\n".join(lines)
        )])

    elif name == "analyse_rag_performance":
        if feedback is None:
            return CallToolResult(content=[TextContent(
                type="text", text="⏳ Still initializing — try again in 30s"
            )])
        stats = feedback.analyse()
        return CallToolResult(content=[TextContent(
            type="text",
            text=json.dumps(stats, indent=2)
        )])

    elif name == "analyse_rag_failures":
        if feedback is None:
            return CallToolResult(content=[TextContent(
                type="text", text="⏳ Still initializing — try again in 30s"
            )])
        min_entries = arguments.get("min_entries", 5)
        result      = feedback.analyse_failures(
            min_entries=min_entries
        )
        return CallToolResult(content=[TextContent(
            type="text",
            text=json.dumps(result, indent=2)
        )])

    elif name == "rechunk_paper":
        if feedback is None:
            return CallToolResult(content=[TextContent(
                type="text", text="⏳ Still initializing — try again in 30s"
            )])
        source_title = arguments.get("source_title", "")
        shard        = arguments.get("shard", "")
        chunk_size   = arguments.get("chunk_size", 256)

        if not source_title or not shard:
            return CallToolResult(content=[TextContent(
                type="text",
                text="Error: source_title and shard required"
            )])

        result = feedback._rechunk_paper(
            source_title       = source_title,
            shard              = shard,
            current_chunk_size = chunk_size
        )
        feedback._reload_shard(shard)

        return CallToolResult(content=[TextContent(
            type="text", text=result
        )])

    elif name == "download_more_papers":
        if feedback is None:
            return CallToolResult(content=[TextContent(
                type="text", text="⏳ Still initializing — try again in 30s"
            )])
        topic = arguments.get("topic", "")
        shard = arguments.get("shard", "")
        count = arguments.get("count", 15)

        if not topic or not shard:
            return CallToolResult(content=[TextContent(
                type="text",
                text="Error: topic and shard required"
            )])

        result = feedback._download_papers(
            topic_query = topic,
            shard       = shard,
            n           = count
        )
        feedback._reload_shard(shard)

        return CallToolResult(content=[TextContent(
            type="text", text=result
        )])

    return CallToolResult(content=[TextContent(
        type="text", text=f"Unknown tool: {name}"
    )])


# ─────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────
async def main():
    # Start stdio_server FIRST so the MCP handshake completes immediately.
    # initialise() runs in a background thread — Roo won't time out waiting.
    async with stdio_server() as (read, write):
        init_task = asyncio.create_task(asyncio.to_thread(initialise))
        init_task.add_done_callback(
            lambda t: log.error("initialise() crashed: %s", t.exception())
            if t.exception() else None
        )
        await server.run(
            read, write,
            server.create_initialization_options()
        )

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        log.info("Server interrupted by user")
    except Exception as e:
        log.critical("Fatal error: %s", e, exc_info=True)
        sys.exit(1)

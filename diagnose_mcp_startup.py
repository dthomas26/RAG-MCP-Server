#!/usr/bin/env python3
"""Diagnose RAG MCP server startup issues"""

import sys
import os

print("Diagnosing RAG MCP Server startup...", file=sys.stderr, flush=True)

# Step 1: Check Python path
print(f"\n[1/5] Python: {sys.executable}", file=sys.stderr, flush=True)
print(f"Version: {sys.version}", file=sys.stderr, flush=True)

# Step 2: Test basic imports
print("\n[2/5] Testing basic imports...", file=sys.stderr, flush=True)
try:
    import asyncio
    import json
    import logging
    import os
    print("✅ Standard library OK", file=sys.stderr, flush=True)
except Exception as e:
    print(f"❌ Standard library failed: {e}", file=sys.stderr, flush=True)
    sys.exit(1)

# Step 3: Test MCP imports
print("\n[3/5] Testing MCP imports...", file=sys.stderr, flush=True)
try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent, CallToolResult, ListToolsResult
    print("✅ MCP modules OK", file=sys.stderr, flush=True)
except Exception as e:
    print(f"❌ MCP failed: {e}", file=sys.stderr, flush=True)
    sys.exit(1)

# Step 4: Test feedback_loop import (THIS IS LIKELY THE CULPRIT)
print("\n[4/5] Testing feedback_loop import...", file=sys.stderr, flush=True)
try:
    os.chdir("D:\\mcp")
    from feedback_loop import (
        RAGScorer,
        FeedbackLoop,
        RAGEvaluation,
        ChunkScore,
        CHROMA_PATH,
        THRESHOLDS,
    )
    print(f"✅ feedback_loop OK", file=sys.stderr, flush=True)
    print(f"   CHROMA_PATH: {CHROMA_PATH}", file=sys.stderr, flush=True)
    print(f"   THRESHOLDS: {THRESHOLDS}", file=sys.stderr, flush=True)
except Exception as e:
    print(f"❌ feedback_loop FAILED: {e}", file=sys.stderr, flush=True)
    import traceback
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)

# Step 5: Test RAG quality evaluator import
print("\n[5/5] Testing RAG quality evaluator import...", file=sys.stderr, flush=True)
try:
    from rag_quality_evaluator import RAGQualityEvaluator
    print(f"✅ rag_quality_evaluator OK", file=sys.stderr, flush=True)
except Exception as e:
    print(f"❌ rag_quality_evaluator FAILED: {e}", file=sys.stderr, flush=True)
    import traceback
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)

print("\n" + "="*70, file=sys.stderr, flush=True)
print("✅ All imports successful! Server should start.", file=sys.stderr, flush=True)
print("="*70, file=sys.stderr, flush=True)

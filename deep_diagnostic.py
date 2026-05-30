#!/usr/bin/env python3
"""
Deep diagnostic: Simulate MCP server startup and capture all errors
"""

import asyncio
import sys
import os

# Set up stderr logging FIRST
os.chdir("D:\\mcp")

print("="*70, file=sys.stderr, flush=True)
print("DEEP DIAGNOSTIC: Simulating MCP Server Startup", file=sys.stderr, flush=True)
print("="*70, file=sys.stderr, flush=True)

# Step 1: Test feedback_loop initialization
print("\n[1/3] Testing feedback_loop initialization...", file=sys.stderr, flush=True)
try:
    from feedback_loop import (
        RAGScorer,
        FeedbackLoop,
        RAGEvaluation,
        ChunkScore,
        CHROMA_PATH,
        THRESHOLDS,
    )
    print(f"✅ feedback_loop imports OK", file=sys.stderr, flush=True)
    
    # Try creating a RAGScorer without cross_encoder to see if that's the issue
    print(f"   Testing RAGScorer with cross_encoder=None...", file=sys.stderr, flush=True)
    try:
        scorer = RAGScorer(cross_encoder=None)
        print(f"   ✅ RAGScorer(cross_encoder=None) works", file=sys.stderr, flush=True)
    except Exception as e:
        print(f"   ❌ RAGScorer(cross_encoder=None) FAILED: {e}", file=sys.stderr, flush=True)
        import traceback
        traceback.print_exc(file=sys.stderr)
    
except Exception as e:
    print(f"❌ feedback_loop FAILED: {e}", file=sys.stderr, flush=True)
    import traceback
    traceback.print_exc(file=sys.stderr)
    sys.exit(1)

# Step 2: Test CrossEncoder loading
print("\n[2/3] Testing CrossEncoder loading...", file=sys.stderr, flush=True)
try:
    from sentence_transformers import CrossEncoder
    print(f"   Importing from sentence_transformers...", file=sys.stderr, flush=True)
    
    ce = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-2-v2")
    print(f"✅ CrossEncoder loaded successfully", file=sys.stderr, flush=True)
except Exception as e:
    print(f"❌ CrossEncoder loading FAILED: {e}", file=sys.stderr, flush=True)
    import traceback
    traceback.print_exc(file=sys.stderr)

# Step 3: Test full server startup in subprocess
print("\n[3/3] Testing full MCP server startup in subprocess...", file=sys.stderr, flush=True)

import subprocess
import json

print(f"   Starting subprocess...", file=sys.stderr, flush=True)

proc = subprocess.Popen(
    [r"D:\.venv312\Scripts\python.exe", r"d:\mcp\rag_mcp_server.py"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)

# Send initialization message
init_msg = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "test", "version": "1.0"}
    }
}

try:
    proc.stdin.write(json.dumps(init_msg) + "\n")
    proc.stdin.flush()
    
    # Wait for response with timeout
    import threading
    
    response_lines = []
    def read_output():
        try:
            for line in iter(proc.stdout.readline, ''):
                response_lines.append(line)
                if len(response_lines) >= 1:  # Got one response
                    break
        except:
            pass
    
    reader = threading.Thread(target=read_output, daemon=True)
    reader.start()
    reader.join(timeout=5)
    
    if response_lines:
        print(f"✅ Got response from server:", file=sys.stderr, flush=True)
        print(f"   {response_lines[0][:200]}", file=sys.stderr, flush=True)
    else:
        print(f"❌ No response from server (timeout)", file=sys.stderr, flush=True)
        
        # Check if process crashed
        returncode = proc.poll()
        if returncode is not None:
            print(f"   Process exited with code: {returncode}", file=sys.stderr, flush=True)
            
            stderr = proc.stderr.read()
            if stderr:
                print(f"\n   Server stderr output:", file=sys.stderr, flush=True)
                print(stderr, file=sys.stderr, flush=True)

finally:
    try:
        proc.terminate()
        proc.wait(timeout=2)
    except:
        proc.kill()

print("\n" + "="*70, file=sys.stderr, flush=True)
print("DIAGNOSTIC COMPLETE", file=sys.stderr, flush=True)
print("="*70, file=sys.stderr, flush=True)

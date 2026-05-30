#!/usr/bin/env python3
"""
Simulate MCP calling the server via subprocess.
This helps verify the fix for "Connection closed" error.
"""

import subprocess
import json
import sys

print("Starting RAG MCP server...", file=sys.stderr, flush=True)

# Start the MCP server as a subprocess
proc = subprocess.Popen(
    [r"D:\.venv312\Scripts\python.exe", r"d:\mcp\rag_mcp_server.py"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,
    text=True,
)

print("✅ Process started (PID: {})".format(proc.pid), file=sys.stderr, flush=True)

# Send MCP initialization message
init_message = {
    "jsonrpc": "2.0",
    "id": 1,
    "method": "initialize",
    "params": {
        "protocolVersion": "2024-11-05",
        "capabilities": {},
        "clientInfo": {"name": "test-client", "version": "1.0"}
    }
}

print(f"Sending init: {json.dumps(init_message)}", file=sys.stderr, flush=True)

try:
    # Send the message
    msg_line = json.dumps(init_message) + "\n"
    proc.stdin.write(msg_line)
    proc.stdin.flush()
    
    # Try to read response
    print("Waiting for response...", file=sys.stderr, flush=True)
    response = proc.stdout.readline()
    
    if response:
        print(f"✅ Got response: {response}", file=sys.stderr, flush=True)
        try:
            data = json.loads(response)
            print(f"✅ Valid JSON: {data}", file=sys.stderr, flush=True)
        except json.JSONDecodeError as e:
            print(f"❌ Invalid JSON: {e}", file=sys.stderr, flush=True)
    else:
        print("❌ No response (connection may have closed)", file=sys.stderr, flush=True)
        
        # Check if process died
        returncode = proc.poll()
        if returncode is not None:
            print(f"❌ Process exited with code: {returncode}", file=sys.stderr, flush=True)
            
            # Print stderr output
            stderr = proc.stderr.read()
            if stderr:
                print("Process stderr output:", file=sys.stderr, flush=True)
                print(stderr, file=sys.stderr, flush=True)
        
except Exception as e:
    print(f"❌ Error: {e}", file=sys.stderr, flush=True)
    
finally:
    # Clean up
    try:
        proc.terminate()
        proc.wait(timeout=5)
    except:
        proc.kill()

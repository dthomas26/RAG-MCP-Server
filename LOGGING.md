# RAG MCP Server — Logging & Debugging Guide

## Overview

The RAG MCP server now has **file-based logging** that doesn't interfere with the MCP protocol stream. All debug output goes to log files while keeping stdout clean for MCP communication.

## Logging Architecture

```
┌─────────────────────────────────────────┐
│   RAG MCP Server (rag_mcp_server.py)    │
│   - Initialization                      │
│   - Query processing                    │
│   - Error handling                      │
└──────────┬──────────────────────────────┘
           │
           ├─→ stdout (MCP protocol)  ←─→ Roo/Copilot
           │
           ├─→ stderr (errors only)
           │
           └─→ d:\mcp\logs\rag_mcp_YYYYMMDD_HHMMSS.log ←─ View locally
```

## Log Files

Logs are written to: **`D:\mcp\logs\rag_mcp_YYYYMMDD_HHMMSS.log`**

Each run creates a new timestamped log file. This way you can:
- Compare multiple runs
- Debug issues that occur between calls
- Analyze performance over time

## What Gets Logged

### Initialization (when server starts)
```
2026-05-25 12:34:56 [INFO] RAG MCP Server starting — logs at: D:\mcp\logs\rag_mcp_20260525_123456.log
2026-05-25 12:34:57 [INFO] ✅ Embeddings loaded on cuda
2026-05-25 12:34:58 [INFO] ✅ LM Studio connected
2026-05-25 12:34:59 [INFO] 📚 Found 6 collections: ['shard_rag', 'shard_hallucination', ...]
2026-05-25 12:35:02 [INFO] ✅ shard_rag: 9,986 chunks loaded
2026-05-25 12:35:05 [INFO] ✅ Ready — 6/6 shards loaded
```

### Query Processing (when Roo calls query_rag_knowledge)
```
2026-05-25 12:35:30 [INFO] 📌 query_rag_knowledge called
2026-05-25 12:35:30 [INFO]    Question: What is retrieval augmented generation?
2026-05-25 12:35:30 [INFO]    Shard: all
2026-05-25 12:35:30 [INFO]    Routing to shards: ['shard_rag', 'shard_hallucination']
2026-05-25 12:35:30 [DEBUG]    🔍 Querying shard_rag...
2026-05-25 12:35:32 [INFO]    ✅ shard_rag: 3 sources found
2026-05-25 12:35:32 [INFO]    ✅ Query complete: 2 shards processed
```

### Errors
```
2026-05-25 12:35:45 [ERROR] ❌ shard_vector_db query failed: Connection timeout
Traceback (most recent call last):
  File "d:\mcp\rag_mcp_server.py", line 245, in call_tool
    response = engine.query(question)
  ...
```

## How to View Logs

### Option 1: Tail in Real-Time (while Roo is using it)

```bash
# In a separate terminal, watch logs as they happen
D:\.venv312\Scripts\python.exe d:\mcp\tail_logs.py -f

# Or without -f to just view the latest log once
D:\.venv312\Scripts\python.exe d:\mcp\tail_logs.py
```

### Option 2: Open Log File Directly

```bash
# Windows
start D:\mcp\logs\

# Or use any text editor
notepad D:\mcp\logs\rag_mcp_20260525_123456.log
```

### Option 3: View Latest Log with PowerShell

```powershell
# Get the latest log file
$latest = Get-ChildItem D:\mcp\logs\rag_mcp_*.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1

# View it
Get-Content $latest.FullName -Tail 50 -Wait
```

## Log Levels

The logger captures different severity levels:

- **DEBUG**: Detailed operational info (shard querying)
- **INFO**: General flow, initialization, successful queries
- **WARNING**: Non-blocking issues (missing shards)
- **ERROR**: Problems that didn't crash the server
- **CRITICAL**: Fatal errors that shut down the server

## Example Workflow

### 1. Start the Server
```bash
# In VS Code terminal
D:\.venv312\Scripts\python.exe d:\mcp\rag_mcp_server.py
```

### 2. In Another Terminal, Monitor Logs
```bash
D:\.venv312\Scripts\python.exe d:\mcp\tail_logs.py -f
```

### 3. Use Roo Normally
Type your questions in Roo and watch the logs update in real-time showing:
- What question was received
- Which shards were searched
- How many sources were found
- Any errors that occurred

### 4. Stop Monitoring
Press Ctrl+C in the tail_logs terminal

## Debugging Tips

### Server Not Responding?
Check the log for:
- Initialization errors (did embeddings load?)
- LM Studio connection issues
- ChromaDB path not found

### Query Taking Too Long?
Check the log:
- See which shard is slow
- Check for network timeouts
- Look at vector search duration

### Wrong Results?
Check:
- Which shards were routed to
- Number of sources found
- Source document titles

## Log File Rotation

Old logs are NOT automatically deleted. To clean up:

```bash
# Keep only the 10 most recent logs
Get-ChildItem D:\mcp\logs\rag_mcp_*.log | Sort-Object LastWriteTime -Descending | Select-Object -Skip 10 | Remove-Item
```

Or manually delete old files as needed.

## Disable Certain Log Levels

To reduce log verbosity, edit `rag_mcp_server.py`:

```python
# Line ~23, change DEBUG to INFO
logger.setLevel(logging.INFO)  # Don't log DEBUG messages
```

## Integration with Roo

Roo's MCP communication is unaffected. All logging happens:
1. **Off-channel**: To disk, not stdout
2. **Safely**: File I/O doesn't block MCP protocol
3. **Persistently**: Logs survive after Roo closes the connection

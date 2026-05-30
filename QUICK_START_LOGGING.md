# RAG MCP Server — Quick Start Logging Guide

## What Changed?

Your RAG MCP server now has **file-based logging** that works seamlessly with Roo without interfering with Gemma's output processing.

## How It Works

```
Roo (your IDE)
    ↓
Calls MCP server
    ↓
Server logs everything to: D:\mcp\logs\rag_mcp_TIMESTAMP.log
    ↓
Roo processes stdout (clean MCP protocol) → Gemma processes the response
```

## Viewing Logs While Roo Uses the Server

### Option 1: Real-Time Tail (Recommended)

Open a **separate PowerShell terminal** and run:

```powershell
D:\.venv312\Scripts\python.exe d:\mcp\tail_logs.py -f
```

This will show you live updates as Roo queries the server. Press `Ctrl+C` to stop.

### Option 2: View Latest Log Once

```powershell
D:\.venv312\Scripts\python.exe d:\mcp\tail_logs.py
```

Just shows what happened, doesn't follow new updates.

### Option 3: PowerShell Get-Content

```powershell
# View last 50 lines with live updates
Get-Content "D:\mcp\logs\rag_mcp_*.log" -Tail 50 -Wait
```

## What You'll See in Logs

### Startup (when server starts)
```
2026-05-25 11:49:48 [INFO] RAG MCP Server starting — logs at: D:\mcp\logs\rag_mcp_20260525_114948.log
2026-05-25 11:49:50 [INFO] ✅ Embeddings loaded on cuda
2026-05-25 11:49:52 [INFO] ✅ LM Studio connected
2026-05-25 11:49:55 [INFO] 📚 Found 6 collections: ['shard_rag', 'shard_hallucination', ...]
2026-05-25 11:50:05 [INFO] ✅ shard_rag: 9,986 chunks loaded
2026-05-25 11:50:10 [INFO] ✅ Ready — 6/6 shards loaded
```

### When You Ask Roo a Question
```
2026-05-25 11:50:30 [INFO] 📌 query_rag_knowledge called
2026-05-25 11:50:30 [INFO]    Question: What is RAG?
2026-05-25 11:50:30 [INFO]    Shard: all
2026-05-25 11:50:30 [INFO]    Routing to shards: ['shard_rag']
2026-05-25 11:50:32 [INFO]    ✅ shard_rag: 3 sources found
2026-05-25 11:50:32 [INFO]    ✅ Query complete: 1 shards processed
```

### If Something Goes Wrong
```
2026-05-25 11:50:45 [ERROR] ❌ shard_vector_db query failed: Connection timeout
Traceback (most recent call last):
  File "rag_mcp_server.py", line 245, ...
```

## Key Benefits

✅ **Clean stdout**: Roo's MCP protocol stays pristine → Gemma gets correct responses  
✅ **Full visibility**: See exactly what the server is doing  
✅ **Persistent**: Logs are saved to disk for later analysis  
✅ **Timestamped**: Each run gets its own log file  
✅ **No interference**: Logging is completely non-blocking  

## Debugging Workflow

### Problem: Roo says "Connection closed"
1. Check the latest log:
   ```powershell
   $latest = Get-ChildItem D:\mcp\logs\rag_mcp_*.log | Sort-Object LastWriteTime -Descending | Select-Object -First 1
   Get-Content $latest.FullName | Tail -20
   ```
2. Look for startup errors like:
   - `❌ Embeddings failed` → Check LM Studio running on localhost:1234
   - `❌ ChromaDB not found` → Run chroma_ingestion.py first
   - `❌ FATAL ERROR` → See full traceback in log

### Problem: Queries Are Slow
1. Run: `D:\.venv312\Scripts\python.exe d:\mcp\tail_logs.py -f`
2. Ask Roo a question
3. Watch the logs show which shard is slow
4. Look for timeout errors or long query times

### Problem: Wrong Answers
1. Check which shards were queried in the log
2. Verify sources found (should show title, authors, published date)
3. See if the right shard was routed to

## Files You Need to Know

- **Server**: `D:\mcp\rag_mcp_server.py` — The MCP server itself
- **Log directory**: `D:\mcp\logs\` — Where all logs go
- **Tail script**: `D:\mcp\tail_logs.py` — Quick log viewer
- **This guide**: `D:\mcp\LOGGING.md` — Detailed reference

## Done!

Your MCP server is now fully operational with complete debug visibility while keeping the output stream clean for Roo and Gemma.

Start Roo, use `tail_logs.py -f` in another terminal, and watch everything happen in real-time! 🚀

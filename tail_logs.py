#!/usr/bin/env python3
"""
Tail the latest RAG MCP server log in real-time.
Shows all debug output without affecting the MCP protocol stream.
"""

import os
import sys
import time
from pathlib import Path

LOG_DIR = Path("D:\\mcp\\logs")

def get_latest_log():
    """Get the most recent log file."""
    if not LOG_DIR.exists():
        print(f"❌ Log directory not found: {LOG_DIR}")
        return None
    
    logs = sorted(LOG_DIR.glob("rag_mcp_*.log"), reverse=True)
    return logs[0] if logs else None

def tail_log(filepath, follow=True):
    """Tail a log file with optional follow mode."""
    print(f"📋 Tailing: {filepath}")
    print("Press Ctrl+C to stop\n")
    print("="*80)
    
    with open(filepath, 'r') as f:
        # Read existing content
        lines = f.readlines()
        for line in lines:
            print(line, end='')
        
        if not follow:
            return
        
        # Follow mode
        while True:
            try:
                new_lines = f.readlines()
                for line in new_lines:
                    print(line, end='', flush=True)
                
                if not new_lines:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                print("\n" + "="*80)
                print("✅ Stopped tailing")
                break
            except Exception as e:
                print(f"❌ Error: {e}")
                break

if __name__ == "__main__":
    follow = "--follow" in sys.argv or "-f" in sys.argv
    
    latest = get_latest_log()
    if not latest:
        print("❌ No log files found. Start the MCP server first.")
        sys.exit(1)
    
    tail_log(latest, follow=follow)

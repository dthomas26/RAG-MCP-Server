#!/usr/bin/env python3
"""Test MCP server startup without full RAG initialization."""

import asyncio
import sys

print("Testing MCP server setup...", file=sys.stderr, flush=True)

try:
    from mcp.server import Server
    from mcp.server.stdio import stdio_server
    from mcp.types import Tool, TextContent, CallToolResult, ListToolsResult
    print("✅ MCP modules imported", file=sys.stderr, flush=True)
except Exception as e:
    print(f"❌ MCP import failed: {e}", file=sys.stderr, flush=True)
    sys.exit(1)

# Create basic server
server = Server("test-server")

@server.list_tools()
async def list_tools() -> ListToolsResult:
    return ListToolsResult(tools=[
        Tool(
            name="test_tool",
            description="Test tool",
            inputSchema={"type": "object", "properties": {}, "required": []}
        )
    ])

@server.call_tool()
async def call_tool(name: str, arguments: dict) -> CallToolResult:
    return CallToolResult(content=[TextContent(type="text", text="test")])

async def main():
    print("Starting MCP server on stdio...", file=sys.stderr, flush=True)
    try:
        async with stdio_server() as (read, write):
            print("✅ stdio_server started", file=sys.stderr, flush=True)
            await server.run(read, write, server.create_initialization_options())
    except Exception as e:
        print(f"❌ Server run failed: {e}", file=sys.stderr, flush=True)
        raise

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
    except Exception as e:
        print(f"❌ Fatal error: {e}", file=sys.stderr, flush=True)
        sys.exit(1)

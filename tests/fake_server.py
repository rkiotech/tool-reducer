"""A tiny stdio MCP server whose tool list is read from a JSON file, so tests can change it."""
import asyncio
import json
import sys

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


async def list_tools(ctx, params):
    with open(sys.argv[1]) as f:
        spec = json.load(f)
    return types.ListToolsResult(tools=[
        types.Tool(name=name, description=desc, input_schema={
            "type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]})
        for name, desc in spec.items()])


async def call_tool(ctx, params):
    text = f"{params.name}:{params.arguments['id']}"
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)])


async def main():
    server = Server("fake", on_list_tools=list_tools, on_call_tool=call_tool)
    async with stdio_server() as (r, w):
        await server.run(r, w, server.create_initialization_options())


asyncio.run(main())

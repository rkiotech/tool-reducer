"""Expose a MCPGateway as an MCP server with exactly two tools."""
from __future__ import annotations

import json

import mcp_types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

from .engine import EXECUTE_SPEC, SEARCH_SPEC, MCPGateway


def build_server(scout: MCPGateway) -> Server:
    async def list_tools(ctx, params) -> types.ListToolsResult:
        return types.ListToolsResult(tools=[
            types.Tool(**SEARCH_SPEC, annotations=types.ToolAnnotations(read_only_hint=True)),
            types.Tool(**EXECUTE_SPEC, annotations=types.ToolAnnotations(destructive_hint=True)),
        ])

    async def call_tool(ctx, params) -> types.CallToolResult:
        args = params.arguments or {}
        if params.name == "search_tools" and isinstance(args.get("query"), str):
            text = json.dumps(await scout.search(args["query"], args.get("limit")))
            return types.CallToolResult(content=[types.TextContent(type="text", text=text)])
        if params.name == "execute_tool" and isinstance(args.get("name"), str):
            result = await scout.execute(args["name"], args.get("arguments"))
            return types.CallToolResult(content=result.content, is_error=result.is_error,
                                        structured_content=result.structured_content)
        return types.CallToolResult(is_error=True, content=[types.TextContent(
            type="text", text=f"Bad call to {params.name!r}: check the required arguments.")])

    return Server("tool-reducer", version="7.0.0", on_list_tools=list_tools, on_call_tool=call_tool)


async def serve_stdio(scout: MCPGateway) -> None:
    async with scout:
        server = build_server(scout)
        async with stdio_server() as (read, write):
            await server.run(read, write, server.create_initialization_options())


async def serve_http(scout: MCPGateway, host: str, port: int) -> None:
    import uvicorn

    async with scout:
        app = build_server(scout).streamable_http_app(host=host)
        await uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning")).serve()

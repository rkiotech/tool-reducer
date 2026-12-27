"""`tool-reducer init | sync | search | eval | serve`"""
from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError

TEMPLATE = """\
# Your MCP servers (same shape as Claude Desktop's config)
mcpServers:
  filesystem:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "."]
  # remote:
  #   url: https://example.com/mcp
  #   headers: {Authorization: "Bearer ${MY_TOKEN}"}

# Optional: an LLM writes better search text for each tool
llm:
  provider: none            # none | openai | anthropic
  # model: <model name>
  # base_url: http://localhost:11434/v1   # Ollama, Gemini, vLLM, ... use provider: openai

embeddings:
  provider: auto            # auto | fastembed | openai | hash

store:
  type: sqlite              # sqlite | chroma | qdrant

permissions:
  allow: ["*"]
  deny: []                  # e.g. ["*.delete_*", "billing.*"]
"""


async def _run(args) -> int:
    try:
        from .engine import MCPGateway
    except ImportError as exc:
        raise ImportError(f'the command line needs: pip install "tool-reducer[gateway]" ({exc})') from exc

    scout = MCPGateway.from_config(args.config)
    if args.command == "serve":
        from .gateway import serve_http, serve_stdio

        if args.http:
            if args.host not in ("127.0.0.1", "localhost", "::1"):
                logging.warning("HTTP mode has NO authentication; anyone who can reach it can run your tools")
            await serve_http(scout, args.host, args.port)
        else:
            await serve_stdio(scout)
        return 0

    await scout.start(background=False)
    try:
        await scout._wait_connections()
        report = await scout.sync()
        down = report["unreachable"]
        if args.command == "sync":
            print(json.dumps({**report, "total": len(scout.records)}, indent=2))
        elif args.command == "search":
            for hit in await scout.search(args.query, args.limit):
                print(f"{hit['name']}\n    {hit['description'][:100]}")
        elif args.command == "eval":
            cases = [json.loads(line) for line in Path(args.cases).read_text().splitlines() if line.strip()]
            if not cases:
                print("no cases in file")
                return 1
            found = 0
            for case in cases:
                names = [h["name"] for h in await scout.search(case["query"], args.limit)]
                if case["tool"] in names:
                    found += 1
                else:
                    print(f"MISS {case['query']!r}: wanted {case['tool']}, got {names}")
            print(f"top-{args.limit or scout.config.top_k} recall: {found}/{len(cases)} = {found / len(cases):.0%}")
        return 1 if down else 0
    finally:
        await scout.close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tool-reducer", description="All your MCP tools behind two.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    for name, text in [("init", "write a starter config"), ("sync", "index your servers' tools"),
                       ("search", "try a query"), ("eval", "measure search quality"),
                       ("serve", "run the MCP gateway")]:
        p = sub.add_parser(name, help=text)
        p.add_argument("-c", "--config", default="tool-reducer.yaml")
        p.add_argument("-v", "--verbose", action="store_true")
        if name == "search":
            p.add_argument("query")
        if name == "eval":
            p.add_argument("cases", help='JSONL lines: {"query": "...", "tool": "server.tool"}')
        if name in ("search", "eval"):
            p.add_argument("-n", "--limit", type=int)
        if name == "serve":
            p.add_argument("--http", action="store_true", help="Streamable HTTP instead of stdio")
            p.add_argument("--host", default="127.0.0.1")
            p.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    # stdout belongs to the MCP protocol, so logs go to stderr
    logging.basicConfig(stream=sys.stderr, format="tool-reducer: %(message)s", level=logging.WARNING)
    logging.getLogger("tool-reducer").setLevel(logging.DEBUG if args.verbose else logging.INFO)

    if args.command == "init":
        path = Path(args.config)
        if path.exists():
            sys.exit(f"{path} already exists")
        path.write_text(TEMPLATE)
        print(f"wrote {path}. Edit it, then run: tool-reducer sync")
        return
    try:
        sys.exit(asyncio.run(_run(args)))
    except (ConfigError, ValueError, TypeError, ImportError) as exc:
        sys.exit(f"config error: {exc}")
    except KeyboardInterrupt:
        sys.exit(130)

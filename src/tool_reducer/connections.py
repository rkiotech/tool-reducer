"""One long-lived connection per MCP server, with automatic reconnect."""
from __future__ import annotations

import asyncio
import logging
import os
from contextlib import suppress
from typing import Callable

import httpx2
import mcp_types as types
from mcp import Client, MCPError, StdioServerParameters
from mcp.client.stdio import get_default_environment
from mcp.client.streamable_http import streamable_http_client

log = logging.getLogger("tool-reducer")

# Network settings that npx/uvx need. Other variables (API keys etc.) are NOT passed to servers.
_NETWORK_VARS = {"http_proxy", "https_proxy", "no_proxy", "all_proxy", "ssl_cert_file", "ssl_cert_dir",
                 "requests_ca_bundle", "node_extra_ca_certs", "npm_config_registry", "uv_index_url"}


def server_env(spec: dict) -> dict[str, str]:
    env = get_default_environment()
    if spec.get("inherit_env"):
        env.update(os.environ)
    else:
        env.update({k: v for k, v in os.environ.items() if k.lower() in _NETWORK_VARS})
    env.update({k: str(v) for k, v in (spec.get("env") or {}).items()})
    return env


class ServerConnection:
    def __init__(self, name: str, spec: dict, on_change: Callable[[], None], timeout: float):
        self.name, self.spec, self.on_change, self.timeout = name, spec, on_change, timeout
        self.client: Client | None = None
        self.error = "still connecting"
        self.attempted = asyncio.Event()  # set after the first connect attempt
        self._drop = asyncio.Event()
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        self._task = asyncio.create_task(self._run())

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await self._task

    def reconnect(self) -> None:
        self._drop.set()

    async def _run(self) -> None:
        delay = 1.0
        while True:
            try:
                await self._session()
                delay = 1.0
            except asyncio.CancelledError:
                raise
            except BaseException as exc:  # includes exception groups from the transport
                self.error = f"{type(exc).__name__}: {exc}"
                log.warning("server %s unavailable: %s", self.name, self.error)
            self.client = None
            self.attempted.set()
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60)

    async def _session(self) -> None:
        async def on_message(message) -> None:  # pre-2026 servers push notifications here
            if isinstance(message, types.ToolListChangedNotification):
                self.on_change()

        http = None
        if "url" in self.spec:
            http = httpx2.AsyncClient(headers=self.spec.get("headers") or {}, follow_redirects=True,
                                      timeout=httpx2.Timeout(self.timeout, read=300))
            target = streamable_http_client(self.spec["url"], http_client=http)
        else:
            target = StdioServerParameters(
                command=self.spec["command"], args=[str(a) for a in self.spec.get("args", [])],
                env=server_env(self.spec), cwd=self.spec.get("cwd"))
        try:
            async with Client(target, message_handler=on_message, cache=None,
                              read_timeout_seconds=self.timeout) as client:
                self._drop = asyncio.Event()
                self.client, self.error = client, ""
                listener = asyncio.create_task(self._listen(client))
                self.attempted.set()
                self.on_change()
                try:
                    await self._drop.wait()
                finally:
                    self.client = None
                    listener.cancel()
                    with suppress(asyncio.CancelledError, Exception):
                        await listener
        finally:
            if http:
                await http.aclose()

    async def _listen(self, client: Client) -> None:
        """2026-07-28 servers: subscribe for changes. Periodic sync covers the rest."""
        try:
            async with client.listen(tools_list_changed=True) as events:
                async for _ in events:
                    self.on_change()
        except Exception as exc:
            log.debug("server %s: no change subscription (%s)", self.name, exc)

    async def list_tools(self) -> list[types.Tool]:
        client = self.client
        if client is None:
            raise ConnectionError(self.error or "not connected")
        tools, cursor = [], None
        while True:
            page = await client.list_tools(cursor=cursor, cache_mode="bypass")
            tools += page.tools
            cursor = page.next_cursor
            if not cursor:
                return tools

    async def call_tool(self, name: str, arguments: dict) -> types.CallToolResult:
        client = self.client
        if client is None:
            raise ConnectionError(self.error or "not connected")
        try:
            return await client.call_tool(name, arguments)
        except MCPError as exc:
            if exc.code == types.CONNECTION_CLOSED:
                self.reconnect()
            raise  # never retried: the action may already have happened
        except Exception:
            self.reconnect()
            raise

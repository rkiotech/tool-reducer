"""LangChain / LangGraph / Deep Agents adapter for ToolCallTrimmer.

pip install ".[agent]"
"""
from __future__ import annotations

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .trim import NOTE, BatchToolCallTrimmer, ToolCallTrimmer


class ToolCallTrimMiddleware(AgentMiddleware, ToolCallTrimmer):
    """Trims what is sent to the model. The saved history is not changed."""

    def __init__(self, tool_names=("search_tools",), note: str = NOTE):
        AgentMiddleware.__init__(self)
        ToolCallTrimmer.__init__(self, tool_names, note)

    def is_question(self, message):
        return isinstance(message, HumanMessage)

    def call_ids(self, message):
        if not isinstance(message, AIMessage):
            return []
        return [c["id"] for c in message.tool_calls if c["name"] in self.tool_names]

    def shorten(self, message, old_ids):
        if isinstance(message, ToolMessage) and message.tool_call_id in old_ids:
            return message.model_copy(update={"content": self.note})
        return message

    def wrap_model_call(self, request, handler):
        return handler(request.override(messages=self.trim(request.messages)))

    async def awrap_model_call(self, request, handler):
        return await handler(request.override(messages=self.trim(request.messages)))


class BatchToolCallTrimMiddleware(ToolCallTrimMiddleware, BatchToolCallTrimmer):
    """ToolCallTrimMiddleware that trims in batches of `batch` questions."""

    def __init__(self, batch: int = 10, tool_names=("search_tools",), note: str = NOTE):
        AgentMiddleware.__init__(self)
        BatchToolCallTrimmer.__init__(self, batch, tool_names, note)

"""Shorten old search_tools results so they don't pile up in the chat history.

No framework needed. The default handles OpenAI Chat Completions message dicts.
For another message format, subclass and override the three methods below.
"""
from __future__ import annotations

from typing import Any

NOTE = "[old tool search removed; search again if needed]"


class ToolCallTrimmer:
    """Replace results of the named tools from earlier questions with a short note.

    The current question is left alone, calls stay paired with their results,
    and the list you pass in is not modified.
    """

    def __init__(self, tool_names=("search_tools",), note: str = NOTE):
        self.tool_names = set(tool_names)
        self.note = note

    # ---- override these for another message format ----
    def is_question(self, message: Any) -> bool:
        return message.get("role") == "user"

    def call_ids(self, message: Any) -> list[str]:
        """Ids of calls in this message whose results should be trimmed later."""
        return [c["id"] for c in message.get("tool_calls") or []
                if c["function"]["name"] in self.tool_names]

    def shorten(self, message: Any, old_ids: set[str]) -> Any:
        """Return the message with any results for old_ids replaced by the note."""
        if message.get("role") == "tool" and message.get("tool_call_id") in old_ids:
            return {**message, "content": self.note}
        return message

    # ---- the logic ----
    def trim(self, messages: list) -> list:
        current = max((i for i, m in enumerate(messages) if self.is_question(m)), default=0)
        old = {i for m in messages[:current] for i in self.call_ids(m)}
        return [self.shorten(m, old) for m in messages]


class BatchToolCallTrimmer(ToolCallTrimmer):
    """Trim in batches instead of at every new question.

    The history stays unchanged for `batch` questions, then those are trimmed
    together, so a provider's prompt cache is broken less often.
    """

    def __init__(self, batch: int = 10, tool_names=("search_tools",), note: str = NOTE):
        if batch < 1:
            raise ValueError("batch must be at least 1")
        super().__init__(tool_names, note)
        self.batch = batch

    def trim(self, messages: list) -> list:
        starts = [i for i, m in enumerate(messages) if self.is_question(m)]
        done = max(len(starts) - 1, 0) // self.batch * self.batch  # finished questions to trim
        if not done:
            return list(messages)
        old = {i for m in messages[:starts[done]] for i in self.call_ids(m)}
        return [self.shorten(m, old) for m in messages]

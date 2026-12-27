"""Override ToolCallTrimmer for Anthropic Messages API format. No API key needed.

python examples/trim_anthropic.py
"""
from tool_reducer import ToolCallTrimmer


def blocks(message, kind):
    content = message["content"]
    return [b for b in content if b.get("type") == kind] if isinstance(content, list) else []


class AnthropicTrimmer(ToolCallTrimmer):
    def is_question(self, message):
        # Tool results also use role "user", so leave those out.
        return message["role"] == "user" and not blocks(message, "tool_result")

    def call_ids(self, message):
        return [b["id"] for b in blocks(message, "tool_use") if b["name"] in self.tool_names]

    def shorten(self, message, old_ids):
        if not any(b["tool_use_id"] in old_ids for b in blocks(message, "tool_result")):
            return message
        return {**message, "content": [
            {**b, "content": self.note}
            if b.get("type") == "tool_result" and b["tool_use_id"] in old_ids else b
            for b in message["content"]]}


messages = [
    {"role": "user", "content": "Find a tool and check order 42"},
    {"role": "assistant", "content": [
        {"type": "tool_use", "id": "t1", "name": "search_tools", "input": {"query": "order status"}},
        {"type": "tool_use", "id": "t2", "name": "execute_tool",
         "input": {"name": "get_order_status", "arguments": {"order_id": "42"}}}]},
    {"role": "user", "content": [  # two results in one message
        {"type": "tool_result", "tool_use_id": "t1", "content": "[long list of tool schemas]"},
        {"type": "tool_result", "tool_use_id": "t2", "content": "Order 42: shipped"}]},
    {"role": "assistant", "content": "Order 42 has shipped."},
    {"role": "user", "content": "Thanks. And order 43?"},
]

sent = AnthropicTrimmer().trim(messages)
for block in sent[2]["content"]:
    print(block["tool_use_id"], "->", block["content"])

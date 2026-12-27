"""ToolCallTrimmer with OpenAI Chat Completions messages. No API key needed.

python examples/trim_openai.py
"""
from tool_reducer import ToolCallTrimmer


def call(call_id, name, arguments):
    return {"role": "assistant", "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}]}


def result(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


messages = [
    {"role": "user", "content": "Save 'i am boss'"},
    call("c1", "search_tools", '{"query": "save"}'),
    result("c1", '[{"name": "save_to_knowledge_base", "input_schema": {"...": "..."}}]'),
    call("c2", "execute_tool", '{"name": "save_to_knowledge_base", "arguments": {"text": "i am boss"}}'),
    result("c2", "Saved."),
    {"role": "assistant", "content": "Saved."},
    {"role": "user", "content": "Who is the PM of India?"},  # the current question
]

trimmer = ToolCallTrimmer()
sent = trimmer.trim(messages)

# In your agent loop, send the trimmed copy and keep the full history:
#   reply = client.chat.completions.create(model=..., messages=trimmer.trim(messages), tools=...)

for before, after in zip(messages, sent):
    if before != after:
        print("before:", before["content"])
        print("after: ", after["content"])

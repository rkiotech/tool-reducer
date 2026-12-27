"""A minimal agent on any OpenAI-compatible API.

pip install openai
export OPENAI_API_KEY=...  MODEL=...   # optional: OPENAI_BASE_URL for Gemini, Ollama, etc.
python agent_openai.py "your task"
"""
import asyncio
import json
import os
import sys

from openai import AsyncOpenAI

from tool_reducer import MCPGateway


async def main(task: str):
    llm = AsyncOpenAI()
    async with MCPGateway.from_config("tool-reducer.yaml") as scout:
        messages = [{"role": "user", "content": task}]
        for _ in range(10):
            reply = (await llm.chat.completions.create(
                model=os.environ["MODEL"], messages=messages, tools=scout.openai_tools())).choices[0].message
            messages.append(reply.model_dump(exclude_none=True))
            if not reply.tool_calls:
                print(reply.content)
                return
            for call in reply.tool_calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                    if call.function.name == "execute_tool":
                        if input(f"Run {args.get('name')} {args.get('arguments')}? [y/N] ").lower() != "y":
                            raise PermissionError("the user declined this call")
                    output = await scout.dispatch(call.function.name, args)
                except Exception as exc:
                    output = f"ERROR: {exc}"
                messages.append({"role": "tool", "tool_call_id": call.id, "content": output})
        print("stopped after 10 steps")


asyncio.run(main(" ".join(sys.argv[1:]) or "What can you do?"))

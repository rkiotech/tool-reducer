# tool-reducer ✂️

**100 MCP tools in your agent's context? Make it 2.**

**Reduce MCP tool token usage.** If your AI agent has too many tools, fills its context window or picks the wrong tool, tool-reducer puts them all behind two: `search_tools` and `execute_tool`.

tool-reducer is an MCP gateway. It connects to all your MCP servers, indexes their tools in a vector store, and gives your agent just:

| Tool | What it does |
|---|---|
| `search_tools(query)` | Returns the 2 tools that best fit the task, in a short form |
| `execute_tool(name, arguments)` | Validates the arguments and runs the tool |

```
                        ┌─────────────── tool-reducer ───────────────┐
 agent / any LLM ──────▶│ search_tools   hybrid vector + keyword  │──▶ MCP server A
    (2 tools)           │ execute_tool   permissions + validation │──▶ MCP server B
                        │ auto-sync      add / update / delete    │──▶ MCP server C
                        └─────────────────────────────────────────┘
```

## How it works

```
 MCP server tools ──┐
                    ├──▶ index ──▶ vector DB ◀── search_tools("what I want to do")
 your own tools  ───┘                                 │
 (library mode)                                       ▼
                               execute_tool ◀── agent picks a tool
```

1. **Collect:** tool-reducer reads the tools from your MCP servers. In library mode it also takes your own tools (LangChain tools and plain Python functions).
2. **Index:** each tool's name, description and parameter names are turned into embeddings and saved in the vector DB. An optional LLM adds richer search text.
3. **Search:** the agent calls `search_tools`. Vector search and keyword search over the index are combined, and the best matches are returned (2 by default).
4. **Execute:** the agent calls `execute_tool`. tool-reducer checks permissions and arguments, then runs the MCP tool or your function.

The agent sees only these two tools, not the whole tool list.

| Mode | MCP tools | Your own tools |
|---|---|---|
| Library | Yes, through `langchain-mcp-adapters` | Yes |
| MCP gateway | Yes | No. Expose them through an MCP server |

- **Any model:** uses ordinary tool calls only
- **Any MCP server:** stdio or Streamable HTTP
- **Your choice of store:** SQLite (default), Chroma, Qdrant, or write your own
- **Your choice of LLM (optional):** writes richer search text for each tool. OpenAI-compatible APIs (OpenAI, Gemini, Ollama, vLLM) or Anthropic
- **Stays in sync:** new, changed and removed tools are picked up automatically
- **Free to run:** local embeddings and SQLite need no paid service

There are two ways to use it.

## Install

You need Python 3.10 or newer. Install from PyPI, choosing the line for how you will use it:

| Use | Command |
|---|---|
| LangChain library | `pip install "tool-reducer[langchain,local]"` |
| MCP gateway | `pip install "tool-reducer[gateway,local]"` |
| Your own agent loop, no LangChain | `pip install "tool-reducer[local]"` |

`local` adds free local embeddings. Add other extras inside the same brackets:

| Extra | Adds |
|---|---|
| `agent` | LangChain `create_agent` and the trimming middleware |
| `chroma` | Chroma store |
| `qdrant` | Qdrant store |

For example, the gateway with Qdrant: `pip install "tool-reducer[gateway,local,qdrant]"`

Use a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
```

## 1. As a library: your tools, your vector DB, your LLM

```bash
pip install "tool-reducer[langchain,local]"
```

```python
from tool_reducer import ToolReducer

scout = ToolReducer(tools=tools, vector_db=vector_db, llm=model)
agent = create_deep_agent(model=model, tools=scout.client_tools())
```

- `tools`: LangChain tools (including those from `langchain-mcp-adapters`) and plain functions with type hints and a docstring
- `vector_db`: any LangChain `VectorStore`, or leave it out to keep the index in memory. Use a dedicated collection
- `llm`: any LangChain chat model, or leave it out
- `max_workers`: parallel LLM description calls, default the number of CPU cores
- `client_tools()`: returns `search_tools` and `execute_tool`
- `approve=fn`, `allow=[...]`, `deny=[...]`: control what can run
- `top_k`: tools returned per search, default 2
- `compact`: short search results, default on (see below)

**Keeping MCP tools fresh:** `langchain-mcp-adapters` reads the server's current tools on every `get_tools()` call. So pass a loader instead of a list:

```python
async def load_tools():
    return await mcp_client.get_tools() + [my_function]

scout = ToolReducer(tools=load_tools, vector_db=vector_db, llm=model, refresh_interval=300)
```

On the first search or execute after the interval, tool-reducer calls it again and adds, updates and removes entries. To refresh immediately, call `await scout.async_sync()`. If loading fails, the current tools are kept.

Not using LangChain? Call `scout.search()` and `scout.execute()` from your own tool wrappers.

Full example: [`examples/agent_deepagents.py`](https://github.com/rkiotech/tool-reducer/blob/main/examples/agent_deepagents.py).

### Short search results

By default a search result is the tool name, the first sentence of its description and one line of parameters:

```json
{"name": "create_ticket", "description": "Create a ticket.",
 "parameters": "title*, priority(low|high), count:integer, due:date"}
```

`*` means required and a parameter without a type is a string. Allowed values, formats and nested
fields are kept; parameter descriptions are left out. `execute_tool` still checks arguments against
the full schema and returns it when they are wrong. A wrong value that has the right type is **not**
caught, so check the arguments on your own tools. Use `compact=False` if your tools rely on
parameter descriptions, and raise `top_k` if the right tool is often missing.

The gateway and library both work this way. With few tools, loading them all can still be cheaper,
so compare cost on your own setup.

### Keep old searches out of the context

`search_tools` results stay in the chat history and are sent again on every later call. Trim them:

```python
from tool_reducer.middleware import ToolCallTrimMiddleware   # needs the `agent` extra

agent = create_agent(model=model, tools=scout.client_tools(), middleware=[ToolCallTrimMiddleware()])
```

**Batch trimming:** each trim changes earlier history, which can lose prompt-cache
hits. `BatchToolCallTrimMiddleware(batch=10)` (or `BatchToolCallTrimmer(batch=10)` without
LangChain) leaves the history unchanged for 10 questions, then trims them all at once.
Whether this is cheaper depends on your model's caching and chat length, so measure it.
It counts user questions, so it does nothing within one agent task.

```python
from tool_reducer.middleware import BatchToolCallTrimMiddleware   # needs the `agent` extra

agent = create_agent(model=model, tools=scout.client_tools(),
                     middleware=[BatchToolCallTrimMiddleware(batch=10)])
```

With `batch=10`, nothing is trimmed for questions 1–10. At question 11, the search results of the first 10 are trimmed together, and again at question 21 for the next 10. Use it in place of `ToolCallTrimMiddleware`, not alongside it. Runnable example, no API key needed: [`examples/trim_batch_middleware.py`](https://github.com/rkiotech/tool-reducer/blob/main/examples/trim_batch_middleware.py).

Your own agent loop (OpenAI Chat Completions messages):

```python
from tool_reducer import ToolCallTrimmer

sent = ToolCallTrimmer().trim(messages)   # send `sent`, keep `messages`
```

For another message format, subclass `ToolCallTrimmer` and override `is_question`,
`call_ids` and `shorten`. See [`examples/trim_openai.py`](https://github.com/rkiotech/tool-reducer/blob/main/examples/trim_openai.py)
and [`examples/trim_anthropic.py`](https://github.com/rkiotech/tool-reducer/blob/main/examples/trim_anthropic.py).

## 2. As an MCP gateway: no code

```bash
pip install "tool-reducer[gateway,local]"
tool-reducer init             # writes tool-reducer.yaml
tool-reducer sync
tool-reducer serve            # or: tool-reducer serve --http
```

Point your MCP client at `tool-reducer serve` in place of all your other servers. From Python, this mode is `MCPGateway`; see [`examples/agent_openai.py`](https://github.com/rkiotech/tool-reducer/blob/main/examples/agent_openai.py).

The gateway needs MCP SDK 2.x. `langchain-mcp-adapters` currently needs 1.x, so keep the two modes in separate environments.

## Gateway configuration

```yaml
mcpServers:
  github:
    url: https://example.com/mcp
    headers: {Authorization: "Bearer ${GITHUB_TOKEN}"}
  files:
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/data"]

llm:                                   # optional
  provider: openai                     # openai | anthropic | none
  model: your-model-name
  base_url: http://localhost:11434/v1  # e.g. Ollama
  # api_key: ${MY_KEY}

embeddings:
  provider: auto                       # auto | fastembed | openai | hash
  # model / base_url / api_key for `openai`

store:
  type: qdrant                         # sqlite | chroma | qdrant
  url: http://localhost:6333

permissions:
  allow: ["*"]
  deny: ["*.delete_*"]                 # matched against server.tool

search: {top_k: 2, compact: true}     # compact: false returns full schemas
sync:   {interval: 300}                # seconds; 0 = only on change notifications
call_timeout: 60
```

Local (`command`) servers get only a safe set of environment variables plus proxy settings. Give them secrets with `env:`, or set `inherit_env: true` on a server to pass everything.

The `chroma` and `qdrant` stores need the extra of the same name (see [Install](#install)).

## How gateway sync works

- Each tool is fingerprinted. Only new or changed tools are re-embedded and sent to the LLM.
- Tools are searchable with their original text first; LLM descriptions are added after.
- Server change notifications trigger a sync, with a periodic sync as a backstop.
- If a server is **unreachable**, its index entries are kept. Tools are deleted only when a server answers without them, or you remove the server from the config.

## Measure it on your own tools

Don't trust search quality, test it. Write `cases.jsonl`:

```json
{"query": "give the customer their money back", "tool": "shop.create_refund"}
```

```bash
tool-reducer eval cases.jsonl
```

## Security

- `execute_tool` can run **any allowed tool**. Your MCP client will ask you to approve `execute_tool`, not each underlying tool, so use `permissions.deny` for dangerous ones.
- HTTP mode has **no authentication**. Keep it on localhost or put your own auth proxy in front.
- All callers share the same server credentials. There is no per-user permission yet.
- With a cloud LLM or embedding API, your tool names, descriptions and schemas are sent to it.
- LLM-written text is used only for searching. Agents see the server's original description.
- Only connect MCP servers you trust: their descriptions and results reach your agent.

## Limits (v0.1)

- Tools only: MCP resources and prompts are not proxied.
- No interactive OAuth login; pass tokens in `headers`.
- Server requests back to the client (sampling, elicitation) are not forwarded.
- Use one collection per config. Two configs sharing one will delete each other's entries.
- SQLite compares every vector on each search: fine for a few thousand tools.

## Extend

Subclass `Store`, `Embedder` or `Describer` and pass it in:

```python
MCPGateway.from_config("tool-reducer.yaml", store=MyStore())
```

## Develop

```bash
git clone https://github.com/rkiotech/tool-reducer.git
cd tool-reducer
pip install -e ".[dev,chroma,qdrant]"
pytest
```

MIT licensed. If it saves you tokens, a ⭐ helps others find it.

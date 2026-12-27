"""Check when tool-reducer beats loading all tools, with prompt caching on.

    pip install ".[agent]" langchain-openai python-dotenv tiktoken numpy
    export OPENAI_API_KEY=...
    python examples/validate_threshold.py --model openai:MODEL \
        --price-in 0.1 --price-cached 0.01 --price-write 0.125 --price-out 0.5

For every N it runs "load all tools", then tool-reducer with full search results and with
compact ones. Default: N=60,100, k=2, 10 questions (60 questions in total).
OpenAI models only: other providers need explicit cache markers.
"""
import argparse
import csv
import json
import uuid

import tiktoken
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain_core.tools import StructuredTool
from langchain_core.vectorstores import InMemoryVectorStore
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import Field, create_model

from tool_reducer import ToolReducer
from tool_reducer.middleware import ToolCallTrimMiddleware

# 10 services x 10 different tools = 100 tools. "verb object" per tool.
SERVICES = {
    "github": "create issue|find pull_request|create branch|find commit|create release|"
              "find workflow_run|add collaborator|find repository|create gist|find code",
    "slack": "send message|create channel|set reminder|find thread|upload file|"
             "set status|invite member|find emoji|schedule announcement|create poll",
    "sentry": "find error_event|create alert_rule|resolve issue|find release_health|create project|"
              "find performance_trace|assign issue|find session_replay|create cron_monitor|find profile",
    "grafana": "find dashboard|add annotation|create alert|find datasource|create snapshot|"
               "find panel|create playlist|find user_role|silence alert|export report",
    "jira": "create ticket|find sprint|add comment|find epic|create board|"
            "log work|find fix_version|link ticket|find filter|create component",
    "crm": "find customer|create invoice|add note|find deal|create lead|"
           "find contract|update pipeline_stage|find support_case|create quote|merge contact",
    "calendar": "create meeting|find room|cancel event|find free_slot|create out_of_office|"
                "find holiday|share calendar|find attendee_reply|create recurring_event|set working_hours",
    "drive": "find spreadsheet|create folder|share file|find presentation|restore deleted_file|"
             "find storage_quota|move document|find revision|create shortcut|export pdf",
    "shop": "find order|create refund|update stock|find product|create coupon|"
            "find shipment|cancel subscription|find review|create return_label|set price",
    "splunk": "find log_search|create saved_report|find index|create lookup_table|find forwarder|"
              "schedule export_job|find field_extraction|create data_model|find license_usage|delete event_type",
}

PARAMS = {
    "workspace_id": "Identifier of the workspace or account that owns the {item}. Leave empty for the default workspace. Do not guess an identifier from a display name.",
    "project_key": "Key of the project, team or space the {item} belongs to. Matching ignores case. Leave empty to include every project the user can access.",
    "owner": "Email address or user name of the person responsible for the {item}. Use 'me' for the signed-in user. Leave empty when the request names nobody.",
    "assignees": "Comma-separated users who should work on or follow the {item}. Order does not matter and duplicates are ignored.",
    "status": "Lifecycle state of the {item}, such as open, blocked or closed. Accepted values differ between workspaces, so pass the word the user used.",
    "priority": "Urgency of the {item}: lowest, low, medium, high or highest. Set it only when the user states or clearly implies urgency.",
    "labels": "Comma-separated tags attached to the {item}. All listed tags must match when searching. Unknown tags are created when writing.",
    "created_after": "Only consider a {item} created at or after this moment, as an ISO 8601 date-time with offset, for example 2026-01-31T09:00:00+05:30.",
    "created_before": "Only consider a {item} created before this moment, in the same format as created_after. It must be later than created_after.",
    "updated_since": "Only consider a {item} changed since this moment. Accepts an ISO 8601 date-time or a window such as 15m, 24h or 7d.",
    "time_zone": "IANA time zone used to read dates without an offset and to format dates about the {item}, for example Asia/Kolkata.",
    "sort_by": "Field used to order results for the {item}: relevance, created, updated, priority or name.",
    "sort_order": "Direction of ordering for the {item}, asc or desc. The default is desc for dates and asc for names.",
    "cursor": "Opaque pagination cursor returned by an earlier call. Pass it back unchanged with the same filters to get the next page.",
    "fields": "Comma-separated {item} fields to include in the response. Leave empty for identifier, title, status, owner and link.",
    "include_archived": "Set to true to include a {item} that was archived or soft-deleted. It is false by default.",
    "include_comments": "Set to true to return the discussion attached to the {item}. Use only when the user asks about the conversation.",
    "attachments": "Comma-separated file names or links to attach to or match against the {item}. Each link must be reachable.",
    "notify": "Set to true to send the usual notifications to watchers of the {item} after a change.",
    "dry_run": "Set to true to report what would happen to the {item} without changing anything.",
    "idempotency_key": "Unique string that stops a retried request from creating or changing the {item} twice.",
    "locale": "Language and region tag such as en-US or en-IN used to format text returned about the {item}.",
}

GUIDE = (
    "Use this tool only when the request is about a {item}. Put the user's own words that identify "
    "it in 'query' and keep names, numbers and quoted titles exactly as written. Fill an optional "
    "parameter only when the user gave that information; an empty parameter is safer than an "
    "invented one. An empty result does not prove that the {item} does not exist."
)

# Every target is among the first 30 tools, so the same questions work for every N.
CASES = [
    ("Open a new github issue titled 'login fails'", "github_create_issue"),
    ("Show me pull request 42 on github", "github_find_pull_request"),
    ("Cut a new github branch called hotfix", "github_create_branch"),
    ("Post 'deploy done' in slack", "slack_send_message"),
    ("Make a slack channel for the launch", "slack_create_channel"),
    ("Set a slack reminder for the 5pm standup", "slack_set_reminder"),
    ("What error events does sentry have for checkout?", "sentry_find_error_event"),
    ("Add a sentry alert rule for payment failures", "sentry_create_alert_rule"),
    ("Pull up the grafana dashboard for API latency", "grafana_find_dashboard"),
    ("Mark today's deploy on grafana with an annotation", "grafana_add_annotation"),
    ("Raise a jira ticket for the broken export", "jira_create_ticket"),
    ("Which jira sprint is named Phoenix?", "jira_find_sprint"),
    ("Get the CRM details of customer Acme", "crm_find_customer"),
    ("Raise a CRM invoice for Acme", "crm_create_invoice"),
    ("Schedule a meeting with the design team", "calendar_create_meeting"),
    ("Is there a meeting room called Orion?", "calendar_find_room"),
    ("Find the Q3 budget spreadsheet in drive", "drive_find_spreadsheet"),
    ("Make a new drive folder for invoices", "drive_create_folder"),
    ("Where is order 1001 in the shop?", "shop_find_order"),
    ("Give a refund for shop order 1001", "shop_create_refund"),
]

# one question per service, used first; the rest follow if --questions is larger
FIRST = [0, 3, 6, 8, 10, 12, 14, 16, 18, 7]
CASES = [CASES[i] for i in FIRST] + [c for i, c in enumerate(CASES) if i not in FIRST]

SYSTEM = "Use a tool to do what the user asks, then answer briefly. Never ask for more details."
ENC = tiktoken.get_encoding("o200k_base")  # approximate for newer models
called: list[str] = []


def make_tools(count):
    specs = {s: entries.split("|") for s, entries in SERVICES.items()}
    ordered = [(s, specs[s][i]) for i in range(10) for s in specs]  # round robin
    tools = []
    for service, entry in ordered[:count]:
        verb, obj = entry.split()
        name, item = f"{service}_{verb}_{obj}", f"{service} {obj.replace('_', ' ')}"
        fields = {"query": (str, Field(description=f"Name, id or details of the {item}"))}
        for param, text in PARAMS.items():
            fields[param] = (str, Field("", description=text.format(item=item)))

        def run(query: str, _name=name, **kwargs) -> str:
            called.append(_name)
            if "_find_" in _name:
                return json.dumps({"results": [{"id": "REC-42", "title": query, "status": "open",
                                                "owner": "priya", "updated": "2026-12-20"}]})
            return json.dumps({"ok": True, "id": "REC-42", "message": f"Done: {query}"})

        tools.append(StructuredTool.from_function(
            run, name=name, args_schema=create_model(name, **fields),
            description=f"{verb.title()} a {item}. " + GUIDE.format(item=item)))
    return tools


def ask(agent, question):
    """Run one question in a new conversation. Returns (messages, error)."""
    config = {"configurable": {"thread_id": str(uuid.uuid4())}, "recursion_limit": 25}
    error = ""
    try:
        agent.invoke({"messages": [("user", question)]}, config)
    except Exception as exc:  # keep the tokens already spent
        error = f"{type(exc).__name__}: {exc}"[:200]
    return agent.get_state(config).values.get("messages", []), error


def run_mode(model, tools, middleware, cases):
    agent = create_agent(model, tools, middleware=middleware, checkpointer=InMemorySaver(),
                         system_prompt=SYSTEM)
    ask(agent, "Say hello.")  # warm the cache; not counted
    rows = []
    for question, expected in cases:
        called.clear()
        messages, error = ask(agent, question)
        row = {"question": question, "expected": expected, "called": " ".join(called),
               "correct": expected in called, "error": error, "model_calls": 0,
               "searches": 0, "search_tokens": 0, "input": 0, "cache_read": 0,
               "cache_write": 0, "output": 0, "queries": ""}
        queries = []
        for message in messages:
            if message.type == "tool" and message.name == "search_tools":
                row["search_tokens"] += len(ENC.encode(str(message.content)))
            if message.type != "ai":
                continue
            for call in message.tool_calls:
                if call["name"] == "search_tools":
                    queries.append(call["args"].get("query", ""))
            usage = message.usage_metadata or {}
            details = usage.get("input_token_details") or {}
            row["model_calls"] += 1
            row["input"] += usage.get("input_tokens", 0)
            row["output"] += usage.get("output_tokens", 0)
            row["cache_read"] += details.get("cache_read") or 0
            row["cache_write"] += details.get("cache_creation") or 0
        row["searches"], row["queries"] = len(queries), json.dumps(queries)
        rows.append(row)
        print("." if row["correct"] else "x", end="", flush=True)
    print()
    return rows


def summarise(rows, price):
    n = len(rows)
    total = {k: sum(r[k] for r in rows) for k in
             ("correct", "model_calls", "searches", "search_tokens",
              "input", "cache_read", "cache_write", "output")}
    plain = total["input"] - total["cache_read"] - total["cache_write"]
    usd = (plain * price.price_in + total["cache_read"] * price.price_cached
           + total["cache_write"] * price.price_write
           + total["output"] * price.price_out) / 1e6
    return {
        "correct": f"{total['correct']}/{n}",
        "calls": total["model_calls"] / n,
        "searches": total["searches"] / n,
        "tokens_per_search": total["search_tokens"] / total["searches"] if total["searches"] else 0,
        "fresh": (total["input"] - total["cache_read"]) / n,
        "cached_pct": 100 * total["cache_read"] / total["input"] if total["input"] else 0,
        "usd_per_1000": 1000 * usd / n,
    }


def tool_size(model, tools):
    """Real tokens per tool, as the provider counts them."""
    with_tools = model.bind_tools(tools).invoke("hi").usage_metadata["input_tokens"]
    without = model.invoke("hi").usage_metadata["input_tokens"]
    return (with_tools - without) / len(tools)


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, help="openai:MODEL")
    parser.add_argument("--embedding-model", default="text-embedding-3-small")
    parser.add_argument("--price-in", type=float, required=True, help="USD per 1M tokens")
    parser.add_argument("--price-cached", type=float, required=True)
    parser.add_argument("--price-write", type=float, help="default: same as --price-in")
    parser.add_argument("--price-out", type=float, required=True)
    parser.add_argument("--tools", default="60,100", help="values of N, from 30 to 100")
    parser.add_argument("--k", default="2")
    parser.add_argument("--questions", type=int, default=10, help="1 to 20")
    parser.add_argument("--csv", default="threshold.csv")
    args = parser.parse_args()
    if args.price_write is None:
        args.price_write = args.price_in

    sizes = [int(v) for v in args.tools.split(",")]
    ks = [int(v) for v in args.k.split(",")]
    if not all(1 <= v <= 100 for v in sizes):
        parser.error("--tools values must be between 1 and 100")

    cases = CASES[:max(1, args.questions)]

    from langchain_openai import OpenAIEmbeddings

    model = init_chat_model(args.model, max_retries=6)
    embeddings = OpenAIEmbeddings(model=args.embedding_model)
    p, w = args.price_in / args.price_cached, args.price_write / args.price_in
    details, summary = [], []

    for count in sizes:
        tools = make_tools(count)
        y = tool_size(model, tools)
        names = {t.name for t in tools}
        if any(expected not in names for _, expected in cases):
            print(f"note: N={count} lacks some expected tools, so accuracy is not comparable")
        print(f"\nN={count}: about {y:.0f} tokens per tool, {count * y:.0f} in total")

        runs = [("all", None)] + [(m, k) for k in ks for m in ("reducer", "compact")]
        for mode, k in runs:
            print(f"  {mode} {'' if k is None else f'k={k}'} ", end="", flush=True)
            if mode == "all":
                rows = run_mode(model, tools, [], cases)
            else:
                reducer = ToolReducer(tools, vector_db=InMemoryVectorStore(embeddings),
                                      cache_path=None, top_k=k, compact=mode == "compact")
                rows = run_mode(model, reducer.client_tools(), [ToolCallTrimMiddleware()], cases)
            details += [{"N": count, "mode": mode, "k": k or "", **r} for r in rows]
            result = {"N": count, "mode": mode, "k": k, "y": y, **summarise(rows, args)}
            summary.append(result)
            print(f"    correct {result['correct']}, ${result['usd_per_1000']:.3f} per 1000 questions")

            # save after every run, so stopping early does not lose finished runs
            with open(args.csv, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(details[0]))
                writer.writeheader()
                writer.writerows(details)

    print(f"\np = {p:g}, w = {w:g}\n")
    print(f"{'N':>4} {'mode':8} {'k':>2} {'correct':>7} {'calls':>5} {'searches':>8} "
          f"{'tok/search':>10} {'fresh tok':>9} {'cached':>6} {'$/1000':>8}  cheaper  predicted N*")
    for r in summary:
        line = (f"{r['N']:>4} {r['mode']:8} {r['k'] or '-':>2} {r['correct']:>7} {r['calls']:>5.2f} "
                f"{r['searches']:>8.2f} {r['tokens_per_search']:>10.0f} {r['fresh']:>9.0f} "
                f"{r['cached_pct']:>5.0f}% {r['usd_per_1000']:>8.3f}")
        if r["mode"] != "all":
            base = next(b for b in summary if b["N"] == r["N"] and b["mode"] == "all")
            winner = "reducer" if r["usd_per_1000"] < base["usd_per_1000"] else "all"
            predicted = r["fresh"] * (p * w + 1) / (2 * r["y"])
            line += f"  {winner:7}  {predicted:.0f}"
        print(line)
    print(f"\n'cheaper' is measured. 'predicted N*' is the formula; compare the two.")
    print(f"Per-question data (with the search queries) saved to {args.csv}")


if __name__ == "__main__":
    main()

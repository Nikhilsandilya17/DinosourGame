"""Agent: type "start" and it plays the game through the MCP server's tools.

  python agent.py            LLM agent (OPENAI_API_KEY; optional OPENAI_BASE_URL, DINO_MODEL)
  python agent.py --mock     scripted agent, no LLM (same MCP tools)
  python web.py              same agent behind a small web UI with live game view and tool logs
"""
import argparse
import asyncio
import json
import os
import sys
import time
from pathlib import Path
from typing import Callable

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

Log = Callable[[dict], None]

SERVER = StdioServerParameters(command=sys.executable, args=[str(Path(__file__).parent / "mcp_server.py")])


def system_prompt(realtime: bool) -> str:
    return f"""You play a Chrome-style dino game by calling tools. You never decide jump/duck yourself:
the game engine computes the timing. When the user says start, call in order:
1. load_obstacles  2. compute_plan  3. schedule_actions (pass the plan's `actions` unchanged)
4. start_game with realtime={str(realtime).lower()}  5. get_result.
Then reply with a one-line summary: status and obstacles cleared."""


def _text(result) -> str:
    return "".join(c.text for c in result.content if getattr(c, "text", None))


async def call_tool(session: ClientSession, name: str, args: dict, log: Log) -> str:
    log({"type": "tool_call", "name": name, "args": args})
    t0 = time.perf_counter()
    text = _text(await session.call_tool(name, args))
    log({"type": "tool_result", "name": name, "ms": round((time.perf_counter() - t0) * 1000), "result": text})
    return text


async def mock_agent(session: ClientSession, log: Log, realtime: bool = False) -> str:
    log({"type": "info", "text": "mock agent (no LLM): fixed tool sequence"})
    await call_tool(session, "load_obstacles", {}, log)
    plan = json.loads(await call_tool(session, "compute_plan", {}, log))
    await call_tool(session, "schedule_actions", {"actions": plan["actions"]}, log)
    await call_tool(session, "start_game", {"realtime": realtime}, log)
    result = json.loads(await call_tool(session, "get_result", {}, log))
    return f"Game {result['status']}: cleared {result['cleared']}/{result['total']} obstacles."


async def llm_agent(session: ClientSession, history: list, log: Log, max_steps: int = 12) -> str:
    from openai import AsyncOpenAI

    client = AsyncOpenAI()
    model = os.environ.get("DINO_MODEL", "gpt-4o-mini")
    tools = [
        {"type": "function", "function": {"name": t.name, "description": t.description or "", "parameters": t.inputSchema}}
        for t in (await session.list_tools()).tools
    ]
    for step in range(1, max_steps + 1):
        t0 = time.perf_counter()
        resp = await client.chat.completions.create(model=model, messages=history, tools=tools)
        msg = resp.choices[0].message
        names = [tc.function.name for tc in msg.tool_calls or []]
        log({"type": "llm", "step": step, "ms": round((time.perf_counter() - t0) * 1000), "tool_calls": names})
        history.append(msg.model_dump(exclude_none=True))
        if not msg.tool_calls:
            return msg.content or ""
        for tc in msg.tool_calls:
            text = await call_tool(session, tc.function.name, json.loads(tc.function.arguments or "{}"), log)
            history.append({"role": "tool", "tool_call_id": tc.id, "content": text})
    return "stopped: max steps reached"


def use_llm(force_mock: bool) -> bool:
    return not force_mock and bool(os.environ.get("OPENAI_API_KEY"))


def print_log(event: dict) -> None:
    if event["type"] == "tool_call":
        print(f"  → {event['name']}({json.dumps(event['args'])[:120]})")
    elif event["type"] == "tool_result":
        print(f"  ← {event['name']} [{event['ms']} ms] {event['result'][:120]}")
    elif event["type"] == "llm":
        print(f"  LLM step {event['step']} [{event['ms']} ms] → {event['tool_calls'] or 'final answer'}")
    else:
        print(f"  {event.get('text', event)}")


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true", help="scripted agent without an LLM")
    args = p.parse_args()
    llm = use_llm(args.mock)
    if not args.mock and not llm:
        raise SystemExit("set OPENAI_API_KEY, or run with --mock")

    async with stdio_client(SERVER) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        history = [{"role": "system", "content": system_prompt(realtime=False)}]
        while True:
            try:
                user = input("> ").strip()
            except EOFError:
                break
            if user.lower() in ("quit", "exit"):
                break
            if not user:
                continue
            if llm:
                history.append({"role": "user", "content": user})
                print(await llm_agent(session, history, print_log))
            else:
                print(await mock_agent(session, print_log) if user.lower() == "start" else "type 'start'")


if __name__ == "__main__":
    asyncio.run(main())

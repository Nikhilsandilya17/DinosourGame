"""Small web UI: type "start", watch the agent play, and see every tool call it makes.

  python web.py            LLM agent if OPENAI_API_KEY is set, otherwise the mock agent
  python web.py --mock     always use the mock agent (no LLM)
Then open http://127.0.0.1:8000
"""
import argparse
import asyncio
import json
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import uvicorn
from mcp import ClientSession
from mcp.client.stdio import stdio_client
from starlette.applications import Starlette
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Route

from agent import SERVER, _text, llm_agent, mock_agent, system_prompt, use_llm

ARGS = argparse.Namespace(mock=False)
ctx: dict = {}


@asynccontextmanager
async def lifespan(app):
    async with AsyncExitStack() as stack:
        read, write = await stack.enter_async_context(stdio_client(SERVER))
        session = await stack.enter_async_context(ClientSession(read, write))
        await session.initialize()
        ctx.update(session=session, lock=asyncio.Lock(),
                   history=[{"role": "system", "content": system_prompt(realtime=True)}])
        yield


async def index(request):
    return FileResponse(Path(__file__).parent / "static" / "index.html")


LIVE_FILE = Path(__file__).parent / ".live.json"


async def live(request):
    """Game state + tool calls published by an MCP server run by an external agent (e.g. Copilot chat)."""
    try:
        return JSONResponse(json.loads(LIVE_FILE.read_text()))
    except (FileNotFoundError, json.JSONDecodeError):
        return JSONResponse({})


async def chat(request):
    message = ((await request.json()).get("message") or "").strip()
    session: ClientSession = ctx["session"]
    queue: asyncio.Queue = asyncio.Queue()
    log = queue.put_nowait
    llm = use_llm(ARGS.mock)

    async def run_agent():
        try:
            if llm:
                ctx["history"].append({"role": "user", "content": message})
                reply = await llm_agent(session, ctx["history"], log)
            elif message.lower() == "start":
                reply = await mock_agent(session, log, realtime=True)
            else:
                reply = "Type 'start' to play."
            log({"type": "reply", "text": reply})
        except Exception as e:  # surface failures in the UI instead of a silent stream end
            log({"type": "error", "text": f"{type(e).__name__}: {e}"})

    async def push_state():
        res = await session.call_tool("get_state", {})
        if not res.isError:
            log({"type": "state", "state": json.loads(_text(res))})

    async def watch(task: asyncio.Task):
        # Viewer only: polls the engine for frames. Not an agent action, so not shown in the tool log.
        while not task.done():
            await push_state()
            await asyncio.sleep(1 / 30)

    async def stream():
        if ctx["lock"].locked():
            yield json.dumps({"type": "error", "text": "a game is already running"}) + "\n"
            return
        async with ctx["lock"]:
            yield json.dumps({"type": "info", "text": f"agent mode: {'LLM' if llm else 'mock (no LLM)'}"}) + "\n"
            task = asyncio.create_task(run_agent())
            watcher = asyncio.create_task(watch(task))
            while not (task.done() and queue.empty()):
                try:
                    yield json.dumps(await asyncio.wait_for(queue.get(), 0.1)) + "\n"
                except asyncio.TimeoutError:
                    pass
            await watcher
            await push_state()
            while not queue.empty():
                yield json.dumps(queue.get_nowait()) + "\n"

    return StreamingResponse(stream(), media_type="application/x-ndjson")


app = Starlette(routes=[Route("/", index), Route("/live", live), Route("/chat", chat, methods=["POST"])],
                lifespan=lifespan)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--mock", action="store_true")
    p.add_argument("--port", type=int, default=8000)
    ARGS = p.parse_args()
    uvicorn.run(app, host="127.0.0.1", port=ARGS.port)

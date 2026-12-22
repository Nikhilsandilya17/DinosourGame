"""MCP server that exposes the game engine to the agent (stdio transport).

Never print to stdout here: stdout carries the MCP protocol.
"""
import asyncio
import functools
import inspect
import json
import os
import time
from pathlib import Path

from mcp.server.fastmcp import FastMCP

from engine import Game, Physics
from planner import compute_plan as plan_obstacles

mcp = FastMCP("dino-game")
DEFAULT_FILE = str(Path(__file__).parent / "obstacles.json")
state: dict = {"obstacles": None, "game": None, "run": 0, "calls": [], "player": None}
physics = Physics()

# Optional: publish live game state + tool calls to a file so web.py can draw a game
# played by an external agent (e.g. Copilot chat). Off unless DINO_LIVE_FILE is set.
LIVE_FILE = os.environ.get("DINO_LIVE_FILE")


def _publish() -> None:
    if not LIVE_FILE:
        return
    game = state["game"]
    data = {"run": state["run"], "calls": state["calls"], "state": game.state() if game else None}
    tmp = LIVE_FILE + ".tmp"
    Path(tmp).write_text(json.dumps(data))
    os.replace(tmp, LIVE_FILE)


def _short(value) -> str:
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    return text if len(text) <= 300 else text[:300] + "…"


def logged(fn):
    """Record each tool call (name, args, result, ms) for the live viewer."""
    def record(args, result, start):
        state["calls"].append({"name": fn.__name__, "args": _short(args), "result": _short(result),
                               "ms": round((time.perf_counter() - start) * 1000)})
        _publish()

    if inspect.iscoroutinefunction(fn):
        @functools.wraps(fn)
        async def wrapper(**kwargs):
            start = time.perf_counter()
            try:
                result = await fn(**kwargs)
            except Exception as e:
                record(kwargs, f"error: {e}", start)
                raise
            record(kwargs, result, start)
            return result
    else:
        @functools.wraps(fn)
        def wrapper(**kwargs):
            start = time.perf_counter()
            if fn.__name__ == "load_obstacles":  # a new game: start a fresh call log
                state["run"] += 1
                state["calls"] = []
            try:
                result = fn(**kwargs)
            except Exception as e:
                record(kwargs, f"error: {e}", start)
                raise
            record(kwargs, result, start)
            return result
    return wrapper


def _game() -> Game:
    if state["game"] is None:
        raise ValueError("call load_obstacles first")
    return state["game"]


@mcp.tool()
@logged
def load_obstacles(path: str = DEFAULT_FILE) -> dict:
    """Load the obstacle file (x, y, w, h, type) and prepare a fresh game. Call this first."""
    obstacles = json.loads(Path(path).read_text())
    for o in obstacles:
        if not {"x", "y", "w", "h", "type"} <= o.keys():
            raise ValueError(f"obstacle missing fields: {o}")
    state["obstacles"] = obstacles
    state["game"] = Game(obstacles, physics)
    return {"count": len(obstacles), "obstacles": obstacles}


@mcp.tool()
@logged
def compute_plan() -> dict:
    """Compute when to jump or duck for every loaded obstacle, using speed and distance maths.
    Returns {actions: [{tick, action, duration?}], warnings}. Pass `actions` to schedule_actions."""
    _game()
    return plan_obstacles(state["obstacles"], physics)


@mcp.tool()
@logged
def schedule_actions(actions: list[dict]) -> dict:
    """Schedule jump/duck actions: [{tick, action: 'jump'|'duck', duration?}]. Engine runs each at its exact tick."""
    game = _game()
    for a in actions:
        game.schedule(a["tick"], a["action"], a.get("duration", 1))
    return {"scheduled": len(actions)}


@mcp.tool()
@logged
def jump() -> dict:
    """Jump right now (manual control). Ignored while already in the air."""
    game = _game()
    game.schedule(game.tick, "jump")
    return {"scheduled_at": game.tick}


@mcp.tool()
@logged
def duck(ticks: int = 30) -> dict:
    """Duck right now for the given number of ticks (60 ticks = 1 second)."""
    game = _game()
    game.schedule(game.tick, "duck", ticks)
    return {"scheduled_at": game.tick}


async def _play(game: Game) -> None:
    while game.status not in ("won", "lost"):
        _publish()
        await asyncio.sleep(1 / 30)  # yield so viewers can call get_state meanwhile
    _publish()


@mcp.tool()
@logged
async def start_game(realtime: bool = False, wait: bool = True) -> dict:
    """Play the scheduled actions and return the result.
    realtime=False simulates instantly; realtime=True plays at 60 ticks/s (~1 minute, watchable in the UI).
    wait=False (realtime only) returns immediately with status 'running'; then poll get_result."""
    game = _game()
    if not realtime:
        result = game.run_fast()
        _publish()
        return result
    game.start_realtime()
    state["player"] = asyncio.create_task(_play(game))
    if not wait:
        return game.result()
    await state["player"]
    return game.result()


@mcp.tool()
def get_state() -> dict:
    """Live snapshot: tick, speed, dino position and the obstacles currently on screen."""
    return _game().state()


@mcp.tool()
@logged
def get_result() -> dict:
    """Current status (ready/running/won/lost), tick, obstacles cleared and total."""
    return _game().result()


if __name__ == "__main__":
    mcp.run()

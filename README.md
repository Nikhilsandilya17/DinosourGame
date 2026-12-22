# Dino game agent

User types `start` → agent (LLM + tool loop) → MCP server → game engine.

```
python generate_obstacles.py          # writes obstacles.json (50 obstacles, verified winnable)
python agent.py --mock                # no LLM; then type: start
OPENAI_API_KEY=... python agent.py    # LLM agent; then type: start
python web.py --mock                  # web UI at http://127.0.0.1:8000; type: start
pytest
```

| File | Role |
|---|---|
| `engine.py` | Game: fixed 60 ticks/s, speed increases, jump/duck physics, collisions |
| `planner.py` | Jump/duck timing from distance and speed; merges clusters |
| `mcp_server.py` | FastMCP tools: `load_obstacles`, `compute_plan`, `schedule_actions`, `jump`, `duck`, `start_game`, `get_state`, `get_result` |
| `agent.py` | CLI agent; all LLM calls happen before `start_game` |
| `web.py`, `static/index.html` | Web UI: chat box, live game canvas, and a log of every tool call |
| `generate_obstacles.py` | Creates the obstacle file |

The LLM only calls tools. Jump and duck timing is computed in code, so LLM latency never affects play.

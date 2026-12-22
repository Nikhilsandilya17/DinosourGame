"""Planner: decides exactly when to jump or duck. Pure maths, no LLM.

For every obstacle:
  1. find the tick window [a, b] in which it overlaps the dino horizontally
     (uses the real, accelerating speed via Physics.distance)
  2. classify: high bird -> ignore, mid bird -> duck, everything else -> jump
  3. jump: pick the take-off tick in the middle of all safe take-off ticks
  4. a jump can only start after the previous landing; if that is impossible,
     merge neighbouring obstacles into one wide obstacle and jump once
"""
from engine import Physics

MARGIN_PX = 3  # extra vertical clearance
PAD_TICKS = 2  # extra horizontal safety around the overlap window
DUCK_LEAD = 3
DUCK_TAIL = 3


def overlap_window(o: dict, physics: Physics) -> tuple[int, int]:
    c = physics.cfg
    a = b = None
    n = 1
    while True:
        left = o["x"] - physics.distance(n)
        if left + o["w"] <= c.dino_x:
            break
        if left < c.dino_x + c.dino_w:
            a = n if a is None else a
            b = n
        n += 1
    return (a or 1) - PAD_TICKS, (b or 1) + PAD_TICKS


def classify(o: dict, physics: Physics) -> str:
    c = physics.cfg
    if o["y"] >= c.dino_h + MARGIN_PX:
        return "ignore"
    if o["type"] == "bird" and o["y"] >= c.duck_h + MARGIN_PX:
        return "duck"
    return "jump"


def _try_jump(d: dict, earliest: int, physics: Physics) -> int | None:
    profile = physics.jump_profile
    need = d["top"] + MARGIN_PX
    ok = []
    for tj in range(max(earliest, d["a"] - len(profile)), d["a"]):
        # step n of a jump started at tick tj sees height profile[n - tj - 1]
        if all(0 <= n - tj - 1 < len(profile) and profile[n - tj - 1] > need for n in range(d["a"], d["b"] + 1)):
            ok.append(tj)
    return ok[len(ok) // 2] if ok else None


def compute_plan(obstacles: list[dict], physics: Physics | None = None) -> dict:
    physics = physics or Physics()
    demands = []
    for i, o in enumerate(obstacles):
        kind = classify(o, physics)
        if kind == "ignore":
            continue
        a, b = overlap_window(o, physics)
        demands.append({"kind": kind, "a": a, "b": b, "top": o["y"] + o["h"], "ids": [i]})
    demands.sort(key=lambda d: d["a"])

    items: list[dict] = []
    warnings: list[str] = []
    free_tick = 0  # first tick at which a new action may begin
    for d in demands:
        if d["kind"] == "duck":
            start = max(d["a"] - DUCK_LEAD - 1, free_tick)
            end = d["b"] + DUCK_TAIL
            if start > d["a"] - 1:
                warnings.append(f"duck for obstacle {d['ids']} starts late")
            items.append({"kind": "duck", "tick": start, "duration": end - start, "ids": d["ids"], "earliest": free_tick})
            free_tick = end
            continue

        earliest = free_tick
        tick = _try_jump(d, earliest, physics)
        if tick is None and items and items[-1]["kind"] == "jump":
            prev = items.pop()
            d = {**d, "a": prev["a"], "top": max(d["top"], prev["top"]), "ids": prev["ids"] + d["ids"]}
            earliest = prev["earliest"]
            tick = _try_jump(d, earliest, physics)
        if tick is None:
            warnings.append(f"no safe jump for obstacle(s) {d['ids']}")
            continue
        items.append({"kind": "jump", "tick": tick, "a": d["a"], "b": d["b"], "top": d["top"], "ids": d["ids"], "earliest": earliest})
        free_tick = tick + len(physics.jump_profile)

    actions = []
    for it in sorted(items, key=lambda it: it["tick"]):
        act = {"tick": it["tick"], "action": it["kind"], "obstacles": it["ids"]}
        if it["kind"] == "duck":
            act["duration"] = it["duration"]
        actions.append(act)
    return {"actions": actions, "warnings": warnings}

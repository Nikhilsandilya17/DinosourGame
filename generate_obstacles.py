"""Generate obstacles.json: obstacles with x, y, w, h, type and gaps that are always clearable.

Run before the game:  python generate_obstacles.py --count 50 --seed 7
"""
import argparse
import json
import random
from pathlib import Path

from engine import Config, Game, Physics
from planner import compute_plan

CACTI = [(20, 35), (30, 50), (55, 40)]  # (width, height): small, large, group
BIRDS = [0, 30, 55]  # bottom heights: low (jump), mid (duck), high (run under)
START_X = 700.0


def generate(count: int, seed: int, cfg: Config = Config()) -> list[dict]:
    rng = random.Random(seed)
    airtime = len(Physics(cfg).jump_profile) / 60
    min_gap = cfg.vmax * airtime + 150  # enough ground time to land and take off again at top speed
    obstacles, x = [], START_X
    for _ in range(count):
        if rng.random() < 0.6:
            w, h = rng.choice(CACTI)
            o = {"type": "cactus", "x": round(x, 1), "y": 0, "w": w, "h": h}
        else:
            o = {"type": "bird", "x": round(x, 1), "y": rng.choice(BIRDS), "w": 40, "h": 25}
        obstacles.append(o)
        x += o["w"] + min_gap + rng.uniform(0, 250)
    return obstacles


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--out", default=str(Path(__file__).parent / "obstacles.json"))
    args = p.parse_args()

    obstacles = generate(args.count, args.seed)
    plan = compute_plan(obstacles)
    game = Game(obstacles)
    for a in plan["actions"]:
        game.schedule(a["tick"], a["action"], a.get("duration", 1))
    result = game.run_fast()
    if result["status"] != "won":
        raise SystemExit(f"generated course is not winnable: {result} {plan['warnings']}")

    Path(args.out).write_text(json.dumps(obstacles, indent=1))
    print(f"wrote {len(obstacles)} obstacles to {args.out} (verified winnable)")


if __name__ == "__main__":
    main()

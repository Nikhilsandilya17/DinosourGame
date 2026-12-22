import json
from pathlib import Path

import pytest

from engine import Game
from generate_obstacles import generate
from planner import compute_plan

OBSTACLES = json.loads((Path(__file__).parent.parent / "obstacles.json").read_text())


def play(obstacles, actions=None):
    game = Game(obstacles)
    for a in actions if actions is not None else compute_plan(obstacles)["actions"]:
        game.schedule(a["tick"], a["action"], a.get("duration", 1))
    return game.run_fast()


def test_obstacle_file_has_50_obstacles():
    assert len(OBSTACLES) == 50
    assert all({"x", "y", "w", "h", "type"} <= o.keys() for o in OBSTACLES)


def test_without_actions_dino_dies_at_first_obstacle():
    result = play(OBSTACLES, actions=[])
    assert result["status"] == "lost" and result["collided_with"] == 0


def test_planned_actions_win_all_50():
    result = play(OBSTACLES)
    assert result["status"] == "won" and result["cleared"] == 50


@pytest.mark.parametrize("seed", range(1, 21))
def test_planner_wins_any_generated_course(seed):
    assert play(generate(50, seed))["status"] == "won"


def test_second_jump_in_air_is_ignored():
    game = Game([{"type": "cactus", "x": 5000, "y": 0, "w": 20, "h": 35}])
    game.schedule(0, "jump")
    game.schedule(5, "jump")
    for _ in range(5):
        game.step()
    vy_before = game.vy
    game.step()
    assert game.vy < vy_before  # a second jump would have reset vy to the take-off velocity


def test_close_cacti_are_merged_into_one_jump():
    close = [
        {"type": "cactus", "x": 700, "y": 0, "w": 20, "h": 35},
        {"type": "cactus", "x": 820, "y": 0, "w": 20, "h": 35},
    ]
    plan = compute_plan(close)
    assert len(plan["actions"]) == 1 and plan["actions"][0]["obstacles"] == [0, 1]
    assert play(close)["status"] == "won"


def test_schedule_rejects_bad_input():
    game = Game(OBSTACLES)
    with pytest.raises(ValueError):
        game.schedule(0, "fly")
    game.step()
    with pytest.raises(ValueError):
        game.schedule(0, "jump")

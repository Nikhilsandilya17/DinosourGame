"""Headless dino game engine.

World model: the dino stays at a fixed x and only moves vertically; obstacles scroll left.
Time is counted in ticks (60 per second) so every run is deterministic.
All jump/duck maths lives here and in planner.py. No LLM is involved at play time.
"""
import threading
import time
from dataclasses import dataclass

DT = 1 / 60


@dataclass(frozen=True)
class Config:
    dino_x: float = 50.0
    dino_w: float = 40.0
    dino_h: float = 47.0
    duck_h: float = 26.0
    jump_velocity: float = 780.0  # px/s at take-off
    gravity: float = 2400.0  # px/s^2
    v0: float = 400.0  # starting scroll speed, px/s
    accel: float = 6.0  # px/s gained per second
    vmax: float = 700.0


class Physics:
    """Closed-form-per-tick maths shared by the engine and the planner."""

    def __init__(self, cfg: Config = Config()):
        self.cfg = cfg
        self._dist = [0.0]  # _dist[n] = distance scrolled after n ticks
        self.jump_profile = self._build_jump_profile()

    def speed(self, n: int) -> float:
        c = self.cfg
        return min(c.vmax, c.v0 + c.accel * (n - 1) * DT)

    def distance(self, n: int) -> float:
        # d = sum(v_i * dt): handles acceleration exactly, unlike d = v * t
        while len(self._dist) <= n:
            self._dist.append(self._dist[-1] + self.speed(len(self._dist)) * DT)
        return self._dist[n]

    def _build_jump_profile(self) -> list[float]:
        """Dino height after each tick of a jump; the last entry is 0 (landing tick)."""
        c = self.cfg
        y, vy, profile = 0.0, c.jump_velocity, []
        while True:
            vy -= c.gravity * DT
            y += vy * DT
            if y <= 0:
                profile.append(0.0)
                return profile
            profile.append(y)


class Game:
    def __init__(self, obstacles: list[dict], physics: Physics | None = None):
        self.physics = physics or Physics()
        self.cfg = self.physics.cfg
        self.obstacles = [dict(o, id=i) for i, o in enumerate(obstacles)]
        self.tick = 0
        self.y = 0.0
        self.vy = 0.0
        self.airborne = False
        self.ducking = False
        self.duck_left = 0
        self.status = "ready"  # ready | running | won | lost
        self.collided_with: int | None = None
        self._queue: dict[int, list[dict]] = {}
        self._lock = threading.RLock()
        self._thread: threading.Thread | None = None

    def schedule(self, tick: int, action: str, duration: int = 1) -> None:
        with self._lock:
            if self.status in ("won", "lost"):
                raise ValueError("game is over")
            if action not in ("jump", "duck"):
                raise ValueError(f"unknown action {action!r}")
            if not isinstance(tick, int) or tick < self.tick:
                raise ValueError(f"tick must be an int >= current tick {self.tick}")
            if action == "duck" and not 1 <= duration <= 300:
                raise ValueError("duck duration must be 1..300 ticks")
            self._queue.setdefault(tick, []).append({"action": action, "duration": duration})

    def step(self) -> None:
        with self._lock:
            if self.status in ("won", "lost"):
                return
            self.status = "running"
            for act in self._queue.pop(self.tick, []):
                self._apply(act)
            self.tick += 1
            self._move_dino()
            self._check_obstacles()

    def _apply(self, act: dict) -> None:
        if act["action"] == "jump" and not self.airborne:  # no double jump
            self.airborne, self.vy, self.duck_left = True, self.cfg.jump_velocity, 0
        elif act["action"] == "duck" and not self.airborne:
            self.duck_left = act["duration"]

    def _move_dino(self) -> None:
        c = self.cfg
        if self.airborne:
            self.vy -= c.gravity * DT
            self.y += self.vy * DT
            if self.y <= 0:
                self.y, self.vy, self.airborne = 0.0, 0.0, False
        self.ducking = False
        if not self.airborne and self.duck_left > 0:
            self.ducking = True
            self.duck_left -= 1

    def obstacle_x(self, o: dict) -> float:
        return o["x"] - self.physics.distance(self.tick)

    def _check_obstacles(self) -> None:
        c = self.cfg
        height = c.duck_h if self.ducking else c.dino_h
        passed = 0
        for o in self.obstacles:
            ox = self.obstacle_x(o)
            if ox + o["w"] <= c.dino_x:
                passed += 1
                continue
            hit_x = ox < c.dino_x + c.dino_w and ox + o["w"] > c.dino_x
            hit_y = self.y < o["y"] + o["h"] and self.y + height > o["y"]
            if hit_x and hit_y:
                self.status, self.collided_with = "lost", o["id"]
                return
        if passed == len(self.obstacles):
            self.status = "won"

    def run_fast(self, max_ticks: int = 20000) -> dict:
        while self.status not in ("won", "lost") and self.tick < max_ticks:
            self.step()
        return self.result()

    def start_realtime(self) -> None:
        """Run at 60 Hz in a background thread; the caller does not have to wait."""
        if self._thread and self._thread.is_alive():
            return
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        next_t = time.perf_counter()
        while self.status not in ("won", "lost"):
            self.step()
            next_t += DT
            time.sleep(max(0.0, next_t - time.perf_counter()))

    def state(self, view_width: float = 800.0) -> dict:
        """Snapshot for viewers: dino plus obstacles currently on screen (screen x)."""
        with self._lock:
            c = self.cfg
            visible = []
            for o in self.obstacles:
                x = self.obstacle_x(o)
                if -o["w"] < x < view_width:
                    visible.append({"id": o["id"], "type": o["type"], "x": round(x, 1), "y": o["y"], "w": o["w"], "h": o["h"]})
            return {
                "status": self.status,
                "tick": self.tick,
                "speed": round(self.physics.speed(max(self.tick, 1)), 1),
                "dino": {"x": c.dino_x, "y": round(self.y, 1), "w": c.dino_w,
                         "h": c.duck_h if self.ducking else c.dino_h, "ducking": self.ducking},
                "obstacles": visible,
            }

    def result(self) -> dict:
        with self._lock:
            cleared = sum(1 for o in self.obstacles if self.obstacle_x(o) + o["w"] <= self.cfg.dino_x)
            return {
                "status": self.status,
                "tick": self.tick,
                "cleared": cleared,
                "total": len(self.obstacles),
                "collided_with": self.collided_with,
            }

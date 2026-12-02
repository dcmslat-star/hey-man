"""Track units across frames; report stable tracks, not single frames."""
from __future__ import annotations

from dataclasses import dataclass, field
from itertools import count

import numpy as np

from .assign import linear_sum_assignment

ROWS, COLS = 32, 18
GATE = 3.5
MAX_DROPOUT = 1.2
CONFIRM_HITS = 2
VELOCITY_ALPHA = 0.5


@dataclass
class Detection:
    side: str            # "ally" | "enemy"
    x: float             # tile coords, y up from the bottom
    y: float
    unit: str
    conf: float
    hp_frac: float = 1.0
    hp_known: bool = False
    exact: bool = False  # side came from game memory, not the model


@dataclass
class Track:
    id: int
    x: float
    y: float
    vx: float = 0.0
    vy: float = 0.0
    seen: float = 0.0
    born: float = 0.0
    hits: int = 0
    conf: float = 0.0
    hp_frac: float = 1.0
    hp_known: bool = False
    exact: bool = False
    # Where the track was first seen. A troop can only be dropped on the
    # owner's half, so the spawn side is a strong clue to who owns it.
    sx: float = 0.0
    sy: float = 16.0
    # Filled in each update: "ally" or "enemy" after the spawn-side check.
    effective: str = "enemy"
    side_votes: dict[str, float] = field(default_factory=lambda: {"ally": 0.0, "enemy": 0.0})
    unit_votes: dict[str, float] = field(default_factory=dict)

    @property
    def side(self) -> str:
        return "ally" if self.side_votes["ally"] >= self.side_votes["enemy"] else "enemy"

    @property
    def unit(self) -> str:
        return max(self.unit_votes, key=self.unit_votes.get) if self.unit_votes else "unknown"

    @property
    def confirmed(self) -> bool:
        return self.hits >= CONFIRM_HITS

    def predict(self, now: float) -> tuple[float, float]:
        dt = max(0.0, now - self.seen)
        return self.x + self.vx * dt, self.y + self.vy * dt

    def record(self, det: Detection, now: float) -> None:
        dt = max(1e-3, now - self.seen)
        nvx = (det.x - self.x) / dt
        nvy = (det.y - self.y) / dt
        self.vx = VELOCITY_ALPHA * nvx + (1 - VELOCITY_ALPHA) * self.vx
        self.vy = VELOCITY_ALPHA * nvy + (1 - VELOCITY_ALPHA) * self.vy
        self.x, self.y = det.x, det.y
        self.seen = now
        self.hits += 1
        self.conf = (self.conf * (self.hits - 1) + det.conf) / self.hits
        self.hp_frac = det.hp_frac
        self.hp_known = bool(getattr(det, "hp_known", False))
        self.exact = bool(getattr(det, "exact", False))
        self.side_votes[det.side] += det.conf
        if det.unit != "unknown":
            # Squared confidence: a strong read dominates the weak, conflicting
            # labels the model throws off around a busy sprite, so the name
            # shown for a track stops flickering between units.
            weight = det.conf * det.conf
            self.unit_votes[det.unit] = self.unit_votes.get(det.unit, 0.0) + weight


class UnitTracker:
    # Units the opponent can legitimately place on our half, so spawn side
    # alone does not prove they are ours.
    ANYWHERE = frozenset({
        "miner", "goblin_drill", "goblin_machine",
        "skeleton", "bat", "goblin", "spear_goblin",
    })

    def __init__(self) -> None:
        self._tracks: list[Track] = []
        self._ids = count(1)

    def reset(self) -> None:
        self._tracks.clear()

    @property
    def tracks(self) -> list[Track]:
        return list(self._tracks)

    @classmethod
    def _side(cls, track: Track, ally_units: set[str]) -> str:
        """Side after the spawn-side sanity check.

        A normal troop cannot be deployed on the opponent's half. If a track
        first appears deep on our side, it is ours even when the model's side
        channel said "enemy". This is what stopped our own defenders being
        treated as an enemy push (and draining the enemy elixir account).
        """
        if track.exact:
            # Memory gave us the real owner; the spawn-side heuristic must not
            # override it.
            return track.side
        if track.side != "enemy":
            return track.side
        if track.sy >= 14.0 or track.unit in cls.ANYWHERE:
            return "enemy"
        # Once the deck is known, only units our deck can make get promoted.
        if ally_units and track.unit not in ally_units:
            return "enemy"
        return "ally"

    def update(
        self, dets: list[Detection], now: float, ally_units: set[str] | None = None
    ) -> tuple[list[Track], list[Track]]:
        ally_units = ally_units or set()
        alive = [t for t in self._tracks if now - t.seen <= MAX_DROPOUT]
        matched: set[int] = set()

        if dets and alive:
            costs = np.full((len(alive), len(dets)), 1e6)
            for i, track in enumerate(alive):
                px, py = track.predict(now)
                for j, det in enumerate(dets):
                    dist = float(np.hypot(px - det.x, py - det.y))
                    if dist <= GATE:
                        costs[i, j] = dist
            rows, cols = linear_sum_assignment(costs)
            for i, j in zip(rows, cols):
                if costs[i, j] >= 1e6:
                    continue
                alive[i].record(dets[j], now)
                matched.add(int(j))

        for j, det in enumerate(dets):
            if j in matched:
                continue
            track = Track(
                id=next(self._ids), x=det.x, y=det.y, born=now,
                sx=det.x, sy=det.y,
            )
            track.record(det, now)
            alive.append(track)

        for track in alive:
            track.effective = self._side(track, ally_units)
        self._tracks = alive
        allies = [t for t in alive if t.confirmed and t.effective == "ally"]
        enemies = [t for t in alive if t.confirmed and t.effective == "enemy"]
        return allies, enemies

"""Per-model win/loss record for the Models card.

The upstream projects publish simulator win rates, but those numbers cannot
predict how a policy behaves behind pixel vision in this app. Every finished
match is therefore attributed to the model that made the most plays and stored
next to the exe, so the ranking can show both:

    published: the upstream author's own evaluation
    local:     how this model has actually done on this PC

Results come from the tower HP already read every frame: a destroyed king is a
win/loss, otherwise the princess-tower count decides, and equal crowns are a
draw. No extra screen is opened, so this works whether or not auto-report is on.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

RESULTS = ("win", "loss", "draw")


class ModelStats:
    def __init__(self, path: str | Path | None = None) -> None:
        self._path = Path(path) if path is not None else None
        self._lock = threading.Lock()
        self._data: dict[str, dict[str, int]] = {}
        self._load()

    # -- persistence -----------------------------------------------------

    def _load(self) -> None:
        if self._path is None or not self._path.is_file():
            return
        try:
            raw = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        models = raw.get("models") if isinstance(raw, dict) else None
        if not isinstance(models, dict):
            return
        for model_id, record in models.items():
            if not isinstance(record, dict):
                continue
            self._data[str(model_id)] = {
                key: int(record.get(key) or 0) for key in RESULTS
            }

    def _save_locked(self) -> None:
        if self._path is None:
            return
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(
                json.dumps({"schema": 1, "models": self._data}, indent=2) + "\n",
                encoding="utf-8",
            )
            tmp.replace(self._path)
        except OSError:
            # A stats file that cannot be written must never stop a match.
            pass

    # -- interface -------------------------------------------------------

    def record(self, model_id: str, result: str) -> None:
        if result not in RESULTS or not model_id:
            return
        with self._lock:
            record = self._data.setdefault(
                str(model_id), {key: 0 for key in RESULTS}
            )
            record[result] += 1
            self._save_locked()

    def summary(self) -> dict[str, dict[str, int | float]]:
        with self._lock:
            out: dict[str, dict[str, int | float]] = {}
            for model_id, record in self._data.items():
                wins = int(record.get("win") or 0)
                losses = int(record.get("loss") or 0)
                draws = int(record.get("draw") or 0)
                played = wins + losses + draws
                out[model_id] = {
                    "wins": wins,
                    "losses": losses,
                    "draws": draws,
                    "played": played,
                    "rate": round(100.0 * wins / played, 1) if played else None,
                }
            return out


def match_result(towers: dict[str, float] | None) -> str | None:
    """Decide the result from the last in-match tower HP reading.

    ``0`` is rubble. A destroyed king ends the match outright; otherwise the
    side with more destroyed princess towers wins, and equal crowns are a draw.
    Unknown readings (``-1`` / missing) make the result unknown instead of
    inventing one.
    """
    towers = towers or {}
    ally_king = towers.get("ally_king", -1)
    enemy_king = towers.get("enemy_king", -1)
    if enemy_king == 0 and ally_king != 0:
        return "win"
    if ally_king == 0 and enemy_king != 0:
        return "loss"

    def down(key: str) -> int | None:
        value = towers.get(key, -1)
        if value == 0:
            return 1
        if value is None or value < 0:
            return None
        return 0

    ally_down = 0
    enemy_down = 0
    for key in ("left_ally_princess", "right_ally_princess"):
        value = down(key)
        if value is None:
            return None
        ally_down += value
    for key in ("left_enemy_princess", "right_enemy_princess"):
        value = down(key)
        if value is None:
            return None
        enemy_down += value
    if enemy_down > ally_down:
        return "win"
    if ally_down > enemy_down:
        return "loss"
    return "draw"


__all__ = ["ModelStats", "match_result", "RESULTS"]

"""Debug overlay: draw every detected unit and its name onto the frame.

The Vision tab streams this so a misread is obvious at a glance - if a troop
has no box, the detector missed it; if a box has the wrong name, the card
matcher is wrong; if our own troop is red, the side is wrong.
"""
from __future__ import annotations

import cv2
import numpy as np

from .screen_consts import TOWER_TILES, tile_to_screenshot

# BGR colours.
ENEMY = (70, 70, 235)
ALLY = (110, 215, 90)
HIDDEN = (140, 140, 140)


def _label(img: np.ndarray, text: str, x: int, y: int, colour: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.34
    (tw, th), _ = cv2.getTextSize(text, font, scale, 1)
    x = max(1, min(x, img.shape[1] - tw - 6))
    top = max(1, y - th - 5)
    cv2.rectangle(img, (x, top), (x + tw + 5, top + th + 5), colour, -1)
    cv2.putText(
        img, text, (x + 2, top + th + 2), font, scale, (20, 20, 20), 1, cv2.LINE_AA
    )


# Box sizes per unit class, in canonical pixels. Drawing every troop at the
# same size made a swarm of spirits look as heavy as a golem.
TINY_UNITS = frozenset({
    "skeleton", "bat", "minion", "mega_minion", "goblin", "spear_goblin",
    "bomber", "dart_goblin", "fire_spirit", "ice_spirit", "heal_spirit",
    "electro_spirit", "spirit_empress", "wall_breaker", "lava_pup",
    "golemite", "elixir_golem_small", "elixir_golem_medium",
    "phoenix_small", "phoenix_egg", "princess", "rascal_boy", "rascal_girl",
    "suspicious_bush", "bomb", "skeleton_barrel", "guard", "giant_snowball",
})
BIG_UNITS = frozenset({
    "golem", "giant", "pekka", "mega_knight", "royal_giant", "giant_skeleton",
    "sparky", "electro_giant", "goblin_giant", "lava_hound", "balloon",
    "inferno_dragon", "goblin_machine", "goblinstein", "rune_giant",
    "royal_guardian", "mighty_miner", "skeleton_king", "elixir_golem_large",
    "boss_bandit", "berserker", "brawler",
})


def _size_for(name: str) -> tuple[int, int]:
    if name in TINY_UNITS:
        return 6, 18
    if name in BIG_UNITS:
        return 14, 40
    return 9, 28


def _draw_unit(img: np.ndarray, track, colour: tuple[int, int, int], side: str) -> None:
    cx, cy = tile_to_screenshot(float(track.x), float(track.y))
    half_w, height = _size_for(str(getattr(track, "unit", "")))
    x0, y0 = cx - half_w, cy - height
    x1, y1 = cx + half_w, cy + 5
    # Clamp to the frame so edge detections still get a visible corner.
    x0 = max(0, x0)
    y0 = max(0, y0)
    x1 = min(img.shape[1] - 1, x1)
    y1 = min(img.shape[0] - 1, y1)
    cv2.rectangle(img, (x0, y0), (x1, y1), colour, 1, cv2.LINE_AA)
    # Corner ticks make the box readable over busy arena art.
    tick = 4
    for ax, ay, bx, by in (
        (x0, y0, x0 + tick, y0), (x0, y0, x0, y0 + tick),
        (x1, y0, x1 - tick, y0), (x1, y0, x1, y0 + tick),
        (x0, y1, x0 + tick, y1), (x0, y1, x0, y1 - tick),
        (x1, y1, x1 - tick, y1), (x1, y1, x1, y1 - tick),
    ):
        cv2.line(img, (ax, ay), (bx, by), colour, 1, cv2.LINE_AA)
    name = str(track.unit or "?").replace("_", " ")
    hp_frac = getattr(track, "hp_frac", None)
    hp_known = bool(getattr(track, "hp_known", False))
    conf = float(getattr(track, "conf", 1.0) or 0.0)
    if hp_known and isinstance(hp_frac, (int, float)):
        name = f"{name} {max(0, min(100, int(round(hp_frac * 100))))}%"
    if side == "enemy" or conf < 0.999:
        name = f"{name} {int(round(max(0.0, min(1.0, conf)) * 100))}%"
    _label(img, name, x0, y0 - 2, colour)


def _draw_towers(img: np.ndarray, state) -> None:
    """Tower HP in the ESP, the way a memory overlay shows it."""
    towers = getattr(state, "tower_hp", {}) or {}
    for name, tiles in TOWER_TILES.items():
        if name not in towers:
            continue
        try:
            hp = float(towers[name])
        except (TypeError, ValueError):
            continue
        if hp < 0:
            continue
        x0, y0, x1, _ = tiles
        cx, cy = tile_to_screenshot((x0 + x1) / 2.0, y0)
        label = {
            "left_enemy_princess": "ENEMY L",
            "right_enemy_princess": "ENEMY R",
            "left_ally_princess": "ALLY L",
            "right_ally_princess": "ALLY R",
            "enemy_king": "ENEMY KING",
            "ally_king": "ALLY KING",
        }.get(name, name.upper())
        text = f"{label} DOWN" if hp <= 0 else f"{label} {int(round(hp))}"
        colour = ENEMY if "enemy" in name else ALLY
        _label(img, text, cx - 24, cy + 12, colour)


def annotate(shot: np.ndarray, state) -> np.ndarray:
    """Return a copy of ``shot`` with an ESP box per detected unit."""
    img = shot.copy()
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    # Allies first so an enemy standing on top draws last.
    for track in getattr(state, "allies", []) or []:
        try:
            _draw_unit(img, track, ALLY, "ally")
        except (AttributeError, TypeError, ValueError):
            continue
    for track in getattr(state, "enemies", []) or []:
        try:
            _draw_unit(img, track, ENEMY, "enemy")
        except (AttributeError, TypeError, ValueError):
            continue
    _draw_towers(img, state)
    return img

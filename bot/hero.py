"""Use a deployed hero's active ability at the right moment.

Clash Royale's heroes (champions) put a round ability button on the right
of the arena once they're deployed; tapping it fires the ability and costs
one elixir. The button is only lit when it can be used, so the bot looks for
the blue disc itself rather than tapping a blind spot: a wrong tap in the
arena is worse than not using the ability.
"""
from __future__ import annotations

import math

import cv2
import numpy as np

# Units that can have an active ability button. Hero forms are the same
# card after it's been played enough times, and the model still reports the
# base unit, so these are the base unit names (from the wiki's Hero pages)
# plus the champions.
HERO_UNITS = frozenset({
    # Champions.
    "archer_queen", "golden_knight", "skeleton_king", "mighty_miner",
    "monk", "little_prince", "boss_bandit", "goblinstein",
    "spirit_empress", "spirit_empress_mounted",
    # Champions not yet given their own model channel: harmless, and ready
    # if a future model reports them.
    "terry", "barbarian_king",
    # Cards with a hero form.
    "balloon", "barbarian", "barbarian_barrel", "battle_healer",
    "berserker", "bowler", "dark_prince", "electro_wizard", "giant",
    "goblin", "ice_golem", "ice_wizard", "knight", "magic_archer",
    "mega_knight", "mega_minion", "minipekka", "musketeer", "tombstone",
    "valkyrie", "wizard",
})
BOWLER_UNITS = frozenset({"bowler", "bowler_hero"})

# Enemy units that are buildings/platforms. They aren't "targets" for the
# bowler's open-lane decision, as requested: cannons, teslas and the like
# don't stop the thrown ball.
_BUILDINGS = frozenset({
    "cannon", "cannon_cart", "tesla", "inferno_tower", "bomb_tower", "mortar",
    "x_bow", "goblin_cage", "goblin_hut", "barbarian_hut", "furnace",
    "elixir_collector", "tombstone", "goblin_drill", "party_hut",
})

# The right-hand strip the ability button floats in, in canonical pixels.
# Measured on a live 720x1280 frame: the lit disc sits at about (335, 497).
# The strip is deliberately wide: the button rides higher or lower with the
# arena camera, but it always hugs the right edge above the hand.
ABILITY_BOX = (286, 350, 367, 540)
ABILITY_CENTRE = (335, 470)
_MIN_AREA = 90.0
_MAX_AREA = 5000.0


def ability_point(shot: np.ndarray) -> tuple[int, int] | None:
    """Centre of the lit ability button, or None when it isn't showing."""
    if shot is None:
        return None
    x0, y0, x1, y1 = ABILITY_BOX
    h, w = shot.shape[:2]
    crop = shot[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, ss, vv = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    # The button's face is a strong blue disc with a light rim.
    blue = ((hh >= 90) & (hh <= 132) & (ss >= 110) & (vv >= 120)).astype(np.uint8)
    blue = cv2.morphologyEx(blue, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(blue, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < _MIN_AREA or area > _MAX_AREA:
            continue
        (cx, cy), radius = cv2.minEnclosingCircle(contour)
        if radius <= 0:
            continue
        circularity = area / (math.pi * radius * radius)
        if circularity < 0.45:
            continue
        # Pick the disc nearest the button's fixed spot, not merely the
        # largest: the button's glow and the cost badge are blue too.
        gx, gy = x0 + cx, y0 + cy
        dist = math.hypot(gx - ABILITY_CENTRE[0], gy - ABILITY_CENTRE[1])
        if best is None or dist < best[0]:
            best = (dist, gx, gy)
    if best is None:
        return None
    dist, gx, gy = best
    if dist > 48.0:
        # Nothing circular where the button lives: don't tap the arena.
        return None
    return (int(round(gx)), int(round(gy)))


def hero_in_range(allies, enemies, radius: float = 5.5):
    """The first of our heroes with an enemy within radius tiles, or None.
    Bowler is excluded: his ability is used by bowler_ability_ready."""
    if not allies or not enemies:
        return None
    for ally in allies:
        unit = getattr(ally, "unit", None)
        if unit not in HERO_UNITS or unit in BOWLER_UNITS:
            continue
        for enemy in enemies:
            if math.hypot(ally.x - enemy.x, ally.y - enemy.y) <= radius:
                return ally
    return None


def hero_deployed(allies):
    """Our first deployed hero, whether or not anything is near it.

    The option means "use the ability when it is up". With no target in
    range a champion's ability still does its job (a charge, a buff, a
    thrown projectile), so waiting for a target just wastes a cooldown.
    """
    for ally in allies or []:
        if getattr(ally, "unit", None) in HERO_UNITS:
            return ally
    return None


# Enemy row at or below this is already in our half (y counts up from our
# king). The ability is only spent for defence when something is actually
# crossing, not for an enemy still walking out of their side.
DEFENCE_ROW = 16.0
# "50/50" band: the ability is a 1-elixir swing, so it is saved for fights
# that are actually close. A big lead does not need it, and a lost fight
# should not throw good elixir after bad.
CLOSE_ELIXIR = 2.0


def ability_situation(allies, enemies, elixir, enemy_elixir) -> str | None:
    """Whether the hero ability should fire now: ``"defend"``, ``"attack"``,
    or ``None``.

    The ability is only used in a close fight ("50/50"):

    * defence, when an enemy is already in our half and neither side has a
      meaningful elixir lead;
    * attack, when a forward push is meeting defenders and the elixir is
      still close, so the ability can decide the exchange.

    A clearly won push, a clearly lost defence, or an empty arena all leave
    the button alone.
    """
    try:
        ours = float(elixir or 0)
        theirs = float(enemy_elixir or 0)
    except (TypeError, ValueError):
        return None
    # A bottomed-out estimate is not a real lead; treat it as neutral.
    if theirs < 2.0:
        theirs = 6.0
    close = abs(ours - theirs) <= CLOSE_ELIXIR

    threats = []
    for enemy in enemies or []:
        try:
            y = float(getattr(enemy, "y", 99) or 0)
        except (TypeError, ValueError):
            continue
        conf = float(getattr(enemy, "conf", 1.0) or 1.0)
        if y < DEFENCE_ROW and conf >= 0.30:
            threats.append(enemy)
    if threats:
        return "defend" if close else None

    if not close:
        return None
    # Attack: our body is forward and their defenders are already there to
    # meet it. An open lane is a won push, not a 50/50.
    forward = [
        ally for ally in (allies or [])
        if float(getattr(ally, "y", 0) or 0) >= 12.0
    ]
    if not forward:
        return None
    for ally in forward:
        ax = float(getattr(ally, "x", 0) or 0)
        ay = float(getattr(ally, "y", 0) or 0)
        for enemy in enemies or []:
            ex = float(getattr(enemy, "x", 0) or 0)
            ey = float(getattr(enemy, "y", 0) or 0)
            if ay - 6.0 <= ey <= ay + 6.0 and abs(ax - ex) <= 6.0:
                return "attack"
    return None


def bowler_ability_ready(allies, enemies, radius: float = 4.5):
    """Our Bowler when he's wide open at the bridge, else None.

    The ball is thrown at the tower when nothing of theirs is in front of
    him. Enemy buildings (cannon, tesla, ...) are ignored: they're
    platforms, not targets. Used with the lit ability button check in the
    runner, so a blind tap never happens.
    """
    for ally in allies or []:
        if getattr(ally, "unit", None) not in BOWLER_UNITS:
            continue
        # Bridge / forward half only: y counts up from our king.
        if ally.y < 11.0:
            continue
        blocked = False
        for enemy in enemies or []:
            if getattr(enemy, "unit", None) in _BUILDINGS:
                continue
            if abs(enemy.x - ally.x) > radius:
                continue
            # Ahead of him, plus a small margin around his feet.
            if -1.5 <= enemy.y - ally.y <= 9.0:
                blocked = True
                break
        if not blocked:
            return ally
    return None

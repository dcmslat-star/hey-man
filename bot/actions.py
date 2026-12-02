"""Score every card on every legal tile; play the best.

Weights come from settings so the UI sliders change behaviour immediately.
"""
from __future__ import annotations

from dataclasses import dataclass

from .units_catalog import FLYERS

ROWS, COLS = 32, 18

# Enemy units that are buildings or platforms. They aren't troops when we
# check whether a lane is open, and they're only worth defending against
# once they actually threaten a tower.
BUILDING_UNITS = frozenset({
    "cannon", "cannon_cart", "tesla", "inferno_tower", "bomb_tower", "mortar",
    "x_bow", "goblin_cage", "goblin_hut", "barbarian_hut", "furnace",
    "elixir_collector", "tombstone", "goblin_drill", "party_hut",
})

# Multi-unit spawns: a splash card trading into these is a winning answer.
SWARM_UNITS = frozenset({
    "skeleton", "bat", "minion", "goblin", "spear_goblin", "barbarian",
    "royal_recruit", "rascal_boy", "rascal_girl", "guard", "wall_breaker",
    "golemite", "lava_pup", "phoenix_small", "elixir_golem_small",
    "elixir_golem_medium", "skeleton_barrel",
})

# Cards whose attack splashes a small area, so they clear swarms.
SPLASH_CARDS = frozenset({
    "wizard", "baby_dragon", "electro_wizard", "ice_wizard", "executioner",
    "bowler", "valkyrie", "dark_prince", "mega_knight", "princess",
    "firecracker", "magic_archer", "bomber", "witch", "skeleton_dragon",
    "skeleton_dragons", "mega_minion", "phoenix", "spirit_empress",
    "goblin_demolisher", "goblinstein", "boss_bandit", "hunter", "mother_witch",
})

# Spells that only make sense on our own troops (Clone, Rage, Mirror, Heal...).
# They must never be cast at the enemy: that is what made the bot "clone the
# enemy's cards". They are dropped from the candidate set entirely.
# Vines is NOT one of these: it entangles enemy troops and grounds flyers, so
# it belongs in defence. It was wrongly listed here and only ever got cycled.
OWN_TROOP_SPELLS = frozenset({
    "clone", "rage", "mirror", "heal", "heal_spirit", "warmth",
})


def is_own_spell(card: dict) -> bool:
    return card.get("type") == "spell" and card.get("name") in OWN_TROOP_SPELLS


def can_hit(card: dict, unit: str) -> bool:
    """Whether a card can damage a unit: flyers need an air-hitting card."""
    return unit not in FLYERS or card.get("target") == "air_ground"


def _troop_targets(state):
    """Enemy troops first: a cannon or tesla isn't the emergency."""
    troops = [e for e in state.enemies if e.unit not in BUILDING_UNITS]
    return troops or list(state.enemies)


def _enemy_tower_open(state, x: int) -> bool:
    key = "left_enemy_princess" if x < COLS // 2 else "right_enemy_princess"
    return state.tower_hp.get(key, 1) == 0


def lane_open(state, x: int, y0: float, y1: float, width: float = 4.5) -> bool:
    """No enemy troops in this lane between y0 and y1. Buildings are
    platforms, not blockers, so they're ignored."""
    for enemy in state.enemies:
        if enemy.unit in BUILDING_UNITS:
            continue
        if abs(enemy.x - x) > width:
            continue
        if y0 <= enemy.y <= y1:
            return False
    return True


@dataclass
class Action:
    slot: int
    card: dict
    x: int
    y: int
    score: float = 0.0
    reason: str = ""

    @property
    def swipe(self) -> bool:
        return self.card.get("type") == "spell"

    def __str__(self) -> str:
        tail = f" {self.reason}" if self.reason else ""
        return f"{self.card['name']}@({self.x},{self.y}) score={self.score:.2f}{tail}"


def dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _edge_factor(x: int) -> float:
    """Corners are almost always the wrong tile: a troop there leaks around
    the lane and gets picked off. Keep strong drops off the last columns."""
    if x <= 0 or x >= COLS - 1:
        return 0.55
    if x == 1 or x == COLS - 2:
        return 0.80
    return 1.0


def _lane_closeness(x: int) -> float:
    """1.0 at a bridge lane centre, falling off toward the arena edge."""
    bridge = 3 if x < COLS // 2 else 14
    return max(0.0, 1.0 - abs(x - bridge) / 4.0)


def nearest(x: int, y: int, units) -> tuple[object | None, float]:
    best, best_d = None, 1e9
    for unit in units:
        d = dist((x, y), (unit.x, unit.y))
        if d < best_d:
            best, best_d = unit, d
    return best, best_d


def cluster(x: int, y: int, units, radius: float) -> list:
    return [u for u in units if dist((x, y), (u.x, u.y)) <= radius]


def score_defence(action: Action, state, cfg: dict, units=None) -> float:
    targets = list(units) if units is not None else _troop_targets(state)
    if not targets:
        return 0.0
    card = action.card
    if is_own_spell(card):
        return 0.0
    target, d = nearest(action.x, action.y, targets)
    if target is None or d > 5.0:
        return 0.0
    if not can_hit(card, target.unit):
        return 0.0

    role = card.get("role", "ranged")
    cost = float(card.get("cost", 4))
    big = target.hp_frac > 0.55
    base = {
        "swarm":   0.35 if big else 0.75,
        "tank":    0.85 if big else 0.60,
        "ranged":  0.45 if big else 0.80,
        "building": 0.55 if big else 0.70,
        "wincon":  0.40 if big else 0.55,
        "cycle":   0.20,
        "spell":   0.15,
    }.get(role, 0.2)
    if target.unit in SWARM_UNITS:
        # A splash card eats a swarm; single-target cards feed it.
        base *= 1.35 if card.get("name") in SPLASH_CARDS else 0.70
    elif big and role == "swarm":
        base *= 0.60
    # Where it lands: ranged units and buildings sit behind the threat,
    # melee meets it head on.
    if role in {"ranged", "building"}:
        ideal = target.y - 2.4
        placement = max(0.0, 1.0 - abs(action.y - ideal) / 5.0)
    elif role in {"tank", "wincon"}:
        ideal = target.y - 0.8
        placement = max(0.0, 1.0 - abs(action.y - ideal) / 4.0)
    else:
        placement = max(0.0, 1.0 - d / 5.0)
    # Answer it in the lane it's in. Distance matters: a tile three columns
    # away often puts the troop out of range or lets the threat walk past.
    lane = max(0.35, 1.0 - abs(action.x - target.x) / 4.0)
    # The closer it is to our king, the more urgent.
    urgency = 1.0 + max(0.0, 10.0 - target.y) / 12.0
    priority = float(cfg.get("defence_priority", 1.2))
    score = base * (0.35 + placement) * (1.0 + target.hp_frac) * lane * urgency * priority
    # Spend efficiently: a cheap answer that does the job beats a big one.
    score /= 0.75 + 0.12 * cost
    # Don't spend a big card on a nearly-dead unit: that is a lost trade.
    if target.hp_frac < 0.30 and cost > 3:
        score *= 0.45
    elif target.hp_frac < 0.50 and cost > 4:
        score *= 0.65
    # The threat is at our tower and will hit it this second: pay whatever it
    # takes, including a big card.
    if target.y < 9:
        score *= 1.25
    return score * _edge_factor(action.x)


def score_spell(action: Action, state, cfg: dict, units=None) -> float:
    enemies = list(units) if units is not None else list(state.enemies)
    if not enemies:
        return 0.0
    card = action.card
    if is_own_spell(card):
        return 0.0
    hits = [u for u in cluster(action.x, action.y, enemies, 2.6)
            if can_hit(card, u.unit)]
    # One spirit is not worth a spell. Two bodies are, or one high-health
    # unit that is already hitting a tower.
    need = max(2, int(cfg.get("spell_min_targets", 2) or 2))
    value = sum(u.hp_frac for u in hits)
    if len(hits) < need:
        at_tower = [
            u for u in hits if u.y <= 10 and u.hp_frac >= 0.6
        ]
        if not at_tower:
            return 0.0
    # Aim at the middle of what is covered, so the spell does not land on
    # the edge of the group and miss half of it.
    accuracy = 1.0
    if hits:
        cx = sum(u.x for u in hits) / len(hits)
        cy = sum(u.y for u in hits) / len(hits)
        accuracy = 0.85 + 0.15 * max(0.0, 1.0 - dist((action.x, action.y), (cx, cy)) / 2.6)
    return min(2.0, value / max(1, card.get("cost", 4))) * accuracy


def score_own_spell(action: Action, state, cfg: dict) -> float:
    """Clone, Rage, Mirror, Heal: only ever worth it on a group of *our* own
    troops. Picking the tile over our allies is what makes these land right
    instead of being thrown at the enemy."""
    if not is_own_spell(action.card):
        return 0.0
    if not state.allies:
        return 0.0
    mine = cluster(action.x, action.y, state.allies, 2.6)
    # Two bodies or more is a real push; a single troop rarely justifies it.
    if len(mine) < 2:
        return 0.0
    value = sum(a.hp_frac for a in mine)
    forward = max(a.y for a in mine)
    # Rage/Clone on a push closer to their tower is worth more; a lone
    # defensive skirmish at the back is not.
    if forward < 8:
        return 0.0
    return min(1.2, value / max(1, action.card.get("cost", 3))) * (
        1.0 + (forward - 8) / 40.0
    )


def score_attack(action: Action, state, cfg: dict) -> float:
    """Anything can be dropped on our half to build or support a push."""
    card = action.card
    if card.get("type") == "spell":
        return 0.0
    role = card.get("role", "ranged")
    if role not in {"wincon", "tank", "ranged", "swarm", "building", "cycle"}:
        return 0.0
    if action.y < 3 or action.y > 16:
        return 0.0
    # Bowler's rolling boulder is his normal attack, so the bot chooses the
    # moment he's sent in. Send him at the bridge only when the lane ahead
    # is clear of enemy troops: platforms (cannon, tesla, ...) are ignored,
    # since the boulder rolls through them and he outranges them.
    if card.get("name") == "bowler":
        if action.y < 11:
            return 0.0
        if not lane_open(state, action.x, action.y + 0.5, action.y + 9.0):
            return 0.0
        # Roll from a bridge lane, never from the arena corner: the boulder
        # then follows the lane the tower is in.
        bridge = 3 if action.x < COLS // 2 else 14
        closeness = max(0.0, 1.0 - abs(action.x - bridge) / 3.0)
        if closeness <= 0.0:
            return 0.0
        aggression = float(cfg.get("aggression", 1.0))
        bonus = (1.05 + 0.30 * aggression) * (0.45 + 0.55 * closeness)
        if _enemy_tower_open(state, action.x):
            bonus *= 1.25
        return bonus
    # A support card or building dropped at the river with nothing in front
    # of it is just elixir for the opponent.
    if role in {"ranged", "swarm", "building"} and not state.allies and action.y > 11:
        return 0.0
    # Prefer the bridge: the closer to the river, the sooner it fights.
    forward = min(1.0, (action.y - 3) / 11.0)
    bias = float(cfg.get("lane_bias", 0.2))
    # Place in a bridge lane rather than at a random column: this is the
    # difference between a push that reaches the tower and one that walks
    # into the corner.
    lane = (0.22 + bias) * _lane_closeness(action.x)
    support = 1.0 if any(a.y > action.y for a in state.allies) else 0.6
    aggression = float(cfg.get("aggression", 1.0))
    score = (0.30 + 0.70 * forward + lane + 0.015 * card.get("cost", 4)) * aggression
    if role == "wincon":
        score += 0.25 * aggression
    if role == "tank":
        # Mid-field is where a tank starts a push, not the bridge itself.
        score += 0.15 * aggression * (1.0 if 8 <= action.y <= 13 else 0.0)
    # Push the side whose princess tower is already down.
    if _enemy_tower_open(state, action.x):
        score += 0.30 * aggression
    # Punish them when they've just spent: their tower is exposed.
    if float(getattr(state, "enemy_elixir", 99) or 99) <= 4.0:
        score *= 1.15
    # Counterpush: support our most advanced troop in its own lane, slightly
    # behind it so the troop tanks for the new card.
    if state.allies:
        lead = max(state.allies, key=lambda a: a.y)
        if abs(action.x - lead.x) <= 3.0 and action.y <= lead.y:
            score *= 1.25
    return score * (0.75 + 0.25 * support) * _edge_factor(action.x)


def score_cycle(action: Action, state, cfg: dict) -> float:
    if not cfg.get("use_cycle", True):
        return 0.0
    if state.enemies or state.allies or state.elixir < 9:
        return 0.0
    return 0.15


SCORERS = (score_defence, score_spell, score_own_spell, score_attack, score_cycle)


def score(action: Action, state, cfg: dict) -> float:
    return max(fn(action, state, cfg) for fn in SCORERS)

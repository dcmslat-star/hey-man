"""Enumerate, score, play the best. Reads strategy knobs live.

Plays the way a patient human does:

* When a real threat has crossed into our half, answer *that* threat with the
  card that actually counters it, placed between the threat and our tower.
  A ranged troop is never dropped on top of a melee threat, and a building is
  only placed where it can pull the push it is meant to stop.
* Spells are aimed at the middle of a real cluster and only when the damage
  is worth the elixir. A damage spell is never cast at empty floor.
* With nothing to answer, bank elixir. Attack only with a plan: support a
  surviving push, use an elixir lead, or cycle the cheapest card at full
  elixir from behind the king.
"""
from __future__ import annotations

import random

from .actions import (
    Action,
    SPLASH_CARDS,
    can_hit,
    dist,
    is_own_spell,
    score_attack,
)
from .legal import TOWER_TILES, legal_tiles
from .units_catalog import FLYERS

# Enemies at or below this row have crossed the river and threaten a tower.
THREAT_ROW = 16
# A princess tower sits around row 6, so anything below this is imminent.
URGENT_ROW = 10
# The last minute of the three-minute match is double elixir.
DOUBLE_ELIXIR_AT = 120.0
# An unknown enemy elixir estimate is treated as a neutral six, so neither
# "they're rich" nor "they're broke" is invented from nothing.
UNKNOWN_ENEMY_ELIXIR = 6.0


def _key(name) -> str:
    """Card/unit names differ in underscores and plurals between the card
    database and the detector; compare them normalised."""
    return str(name or "").replace("_", "").replace("-", "").lower()


# Cards/units that exist to damage a tower. They get answered first and in
# the lane they are walking down.
WINCONS = {_key(n) for n in (
    "hog", "hog_rider", "royal_hog", "royal_giant", "giant", "golem",
    "lava_hound", "balloon", "battle_ram", "ram_rider", "wall_breaker",
    "wall_breakers", "miner", "goblin_drill", "goblin_barrel", "graveyard",
    "x_bow", "mortar", "goblin_giant", "electro_giant", "mega_knight",
    "pekka", "prince", "dark_prince", "skeleton_king", "goblin_machine",
    "rune_giant", "boss_bandit", "goblinstein", "sparky", "skeleton_barrel",
    "elixir_golem_large", "royal_guardian",
)}

# Big single bodies. They hit a tower hard when they arrive, but they are
# slow, so a small efficient answer beats a big one.
TANKS = WINCONS | {_key(n) for n in (
    "giant_skeleton", "valkyrie", "knight", "bowler", "fisherman",
    "barbarian", "elite_barbarian", "ice_golem", "mighty_miner",
    "golden_knight", "lumberjack", "brawler", "berserker",
)}

# Small bodies: one card, many units. Splash clears them; a single-target
# troop feeds them.
SWARMS = {_key(n) for n in (
    "skeleton", "skeletons", "bat", "bats", "minion", "minions",
    "minion_horde", "goblin", "goblins", "spear_goblin", "spear_goblins",
    "goblin_gang", "bomber", "dart_goblin", "fire_spirit", "ice_spirit",
    "electro_spirit", "heal_spirit", "wall_breaker", "wall_breakers",
    "golemite", "lava_pup", "phoenix_small", "royal_recruit",
    "royal_recruits", "rascal_boy", "rascal_girl", "guard", "guards",
    "skeleton_army", "skeleton_barrel", "suspicious_bush",
)}

SPLASH = {_key(n) for n in SPLASH_CARDS} | {_key(n) for n in (
    "bomber", "executioner", "firecracker", "valkyrie", "bowler",
    "baby_dragon", "witch", "wizard",
)}

# Single-target burst that actually kills a tank.
HIGH_DPS = {_key(n) for n in (
    "mini_pekka", "minipekka", "pekka", "prince", "lumberjack",
    "inferno_dragon", "hunter", "barbarian", "barbarians",
    "elite_barbarian", "golden_knight", "boss_bandit", "mighty_miner",
    "royal_ghost", "skeleton_king", "night_witch", "electro_giant",
)}

AIR_DEFENCE = {_key(n) for n in (
    "musketeer", "archer", "archers", "wizard", "electro_wizard",
    "ice_wizard", "princess", "firecracker", "baby_dragon", "mega_minion",
    "minion", "minions", "bat", "bats", "hunter", "flying_machine",
    "executioner", "magic_archer", "spear_goblin", "spear_goblins",
    "dart_goblin", "tesla", "inferno_tower", "inferno_dragon",
    "electro_dragon", "phoenix", "witch", "mother_witch", "skeleton_dragon",
    "skeleton_dragons", "zappy",
)}

# Buildings that pull ground pushes (a hog rider walks to the cannon instead
# of the tower). Spawner huts and siege buildings are not reactive defence.
DEFENSIVE_BUILDINGS = {_key(n) for n in (
    "cannon", "tesla", "inferno_tower", "bomb_tower", "goblin_cage",
)}

SIEGE = {_key(n) for n in ("x_bow", "mortar")}

# Any building on the map. A building does not walk at a card, so it is not a
# threat to stand next to.
BUILDINGS = SIEGE | DEFENSIVE_BUILDINGS | {_key(n) for n in (
    "barbarian_hut", "goblin_hut", "furnace", "tombstone", "elixir_collector",
    "goblin_cage", "cannon_cart", "goblin_demolisher",
)}

# Troops that cross a lane and close on a card in a second or two. A ranged
# defender needs extra room from these: the placement is a beat behind what
# the eye sees, and a royal ghost is on top of a firecracker by then.
FAST_MELEE = {_key(n) for n in (
    "royal_ghost", "bandit", "boss_bandit", "prince", "dark_prince",
    "mini_pekka", "minipekka", "lumberjack", "berserker", "ram_rider",
    "hog", "hog_rider", "royal_hog", "wall_breaker", "wall_breakers",
    "goblin_demolisher", "mighty_miner", "golden_knight", "royal_guardian",
    "brawler", "fisherman",
)}


def _squishy_gap(unit: str) -> float:
    """How far a squishy card has to land from this enemy.

    Fast closers get the widest gap because the picture is a beat old; other
    big bodies get two tiles; small bodies get barely more than touching, so
    a spirit can still be dropped on a swarm."""
    if unit in FAST_MELEE:
        return 2.4
    if unit in TANKS or unit in WINCONS:
        return 2.0
    return 1.5

# Spells that spawn units on the enemy half: offence only, never a defence.
OFFENSIVE_SPELLS = {_key(n) for n in ("graveyard", "goblin_barrel")}

# Spells that cannot hit air at all. The card database says air_ground for
# convenience, but a Log or Earthquake rolled under a Minion does nothing.
GROUND_ONLY_SPELLS = {_key(n) for n in (
    "earthquake", "the_log", "log", "barbarian_barrel", "royal_delivery",
)}

# Area tools: spending one of these on a single body is a lost trade, even if
# the spell technically kills it. Cheap precise spells (Log, Zap, Snowball)
# are the only ones allowed a single target.
AREA_SPELLS = {_key(n) for n in (
    "fireball", "poison", "rocket", "lightning", "earthquake", "vines",
    "tornado", "freeze", "void", "party_rocket", "goblin_curse",
)}

# Spells that travel to their target (a rolling barrel or a thrown delivery).
# They take a moment to arrive, so they are useless against something already
# hitting a tower.
ROLLING_SPELLS = {_key(n) for n in (
    "barbarian_barrel", "the_log", "log", "royal_delivery",
)}

# Spells that hit several bodies.
CROWD_SPELLS = {_key(n) for n in (
    "fireball", "poison", "rocket", "lightning", "earthquake", "arrows",
    "the_log", "log", "barbarian_barrel", "giant_snowball",
    "royal_delivery", "zap", "tornado",
)}

# Our towers. A spell may target the tiles underneath one only when a real
# cluster is already there; a troop or building never can.
OWN_TOWERS = ("left_ally_princess", "right_ally_princess", "ally_king")
ENEMY_TOWERS = ("left_enemy_princess", "right_enemy_princess", "enemy_king")

# Rough princess-tower HP, used only to value offensive spells.
PRINCESS_HP = 3052.0


def _in_own_tower(x: float, y: float, tower_hp: dict[str, float]) -> bool:
    """Whether a tile is inside a standing friendly tower's footprint."""
    for name in OWN_TOWERS:
        if tower_hp.get(name, -1) == 0:
            continue
        x0, y0, x1, y1 = TOWER_TILES[name]
        if x0 <= x <= x1 and y0 <= y <= y1:
            return True
    return False


def _enemy_tower_centres(tower_hp: dict[str, float]) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for name in ENEMY_TOWERS:
        if tower_hp.get(name, -1) == 0:
            continue
        x0, y0, x1, y1 = TOWER_TILES[name]
        out.append(((x0 + x1) / 2.0, (y0 + y1) / 2.0))
    return out


def safe_action(action: Action | None, state) -> Action | None:
    """Last gate before a play leaves the policy.

    It exists because a spell can be aimed at *any* tile, including the tiles
    under our own towers. A fallback once cycled a Vines card at ``(8, 3)`` -
    on top of the king - which is three elixir doing nothing. Every engine,
    including a future external one, runs through this.

    Spells are validated by category, not just "is it a spell":

    * own-troop buffs (Rage/Clone/Heal/Warmth) need an ally under the aim;
    * offensive spells (Graveyard/Goblin Barrel) must be on the enemy half,
      on a live enemy tower;
    * every other spell needs an enemy inside its area.

    A spell aimed at our own tower is only kept when at least two enemies are
    already within two tiles of that tile: that is a genuine emergency, not a
    cycle. Troops and buildings can never land under a standing tower.
    """
    if action is None:
        return None
    card = action.card or {}
    tower_hp = getattr(state, "tower_hp", {}) or {}
    if _in_own_tower(action.x, action.y, tower_hp):
        if card.get("type") != "spell":
            return None
        close = [
            e for e in getattr(state, "enemies", [])
            if dist((action.x, action.y), (e.x, e.y)) <= 2.0
        ]
        if len(close) < 2:
            return None
    if card.get("type") == "spell":
        name = _key(card.get("name"))
        if is_own_spell(card):
            allies = getattr(state, "allies", [])
            if not any(
                dist((action.x, action.y), (a.x, a.y)) <= 2.6 for a in allies
            ):
                return None
        elif name in OFFENSIVE_SPELLS:
            if action.y < 15:
                return None
            if not any(
                dist((action.x, action.y), centre) <= 2.5
                for centre in _enemy_tower_centres(tower_hp)
            ):
                return None
        else:
            # A damage/control spell with nothing in it is a wasted card.
            hits = [
                e for e in getattr(state, "enemies", [])
                if dist((action.x, action.y), (e.x, e.y)) <= 2.6
            ]
            if not hits:
                return None
    return action


# Ranged cards stand this many tiles behind the threat; melee meets it.
IDEAL_DISTANCE = {
    "ranged": 3.0,
    "building": 3.5,
    "cycle": 1.2,
    "swarm": 1.0,
    "tank": 0.8,
    "wincon": 1.2,
}


class ScoringPolicy:
    def __init__(self, db, settings: dict | None = None, seed: int | None = None) -> None:
        self._db = db
        self._settings = settings or {}
        self._rng = random.Random(seed)
        # The last threat we answered: (match time, unit, x, y). One card is
        # usually enough for one push; answering it again a second later is
        # how an elixir bar disappears on nothing.
        self._last_answer: tuple[float, str, float, float] | None = None
        # Normalised card facts, so a unit read by the detector (minipekka)
        # can be looked up against the card database (mini_pekka).
        self._info: dict[str, tuple[int, str, str, str]] = {}
        try:
            for name in db.names():
                card = db.get(name)
                self._info[_key(name)] = (
                    int(card.cost), str(card.role), str(card.type),
                    str(card.target),
                )
        except Exception:  # noqa: BLE001 - a broken db must not stop defence
            self._info = {}

    def update_settings(self, settings: dict) -> None:
        self._settings = settings

    @property
    def _strategy(self) -> dict:
        return self._settings.get("strategy", {})

    def _unit_info(self, unit: str) -> tuple[int, str, str, str]:
        return self._info.get(_key(unit), (3, "", "", "ground"))

    def _unit_cost(self, unit: str) -> int:
        return self._unit_info(unit)[0]

    def _unit_role(self, unit: str) -> str:
        return self._unit_info(unit)[1]

    def candidates(self, state) -> list[Action]:
        left_open = state.tower_hp.get("left_enemy_princess", -1) == 0
        right_open = state.tower_hp.get("right_enemy_princess", -1) == 0
        actions: list[Action] = []
        # ``affordable`` already means "drawn in colour": the game's own signal
        # that the card can be played now. We trust that over the elixir
        # estimate rather than dropping a playable card.
        for hand in state.affordable():
            card = self._db.as_dict(hand.name)
            for x, y in legal_tiles(
                hand.name, card["type"], state.tower_hp, left_open, right_open
            ):
                actions.append(Action(slot=hand.slot, card=card, x=x, y=y))
        return actions

    def choose(self, state) -> Action | None:
        actions = self.candidates(state)
        if not actions:
            return None
        cfg = self._strategy
        self._rng.shuffle(actions)

        threats = self._threats(state)
        if threats:
            # Something is coming: answer it, or bank elixir for the answer.
            # Never ignore a threat to start an unrelated push.
            target = max(threats, key=self._danger)
            if self._answer_in_progress(state, target):
                # A card we played moments ago is already on it. Adding a
                # second one is how nine elixir goes on two elixir of wall
                # breakers; let the first answer fight.
                return None
            action = safe_action(self._defend(state, threats, actions, cfg), state)
            if action is not None:
                self._last_answer = (
                    float(state.t), _key(target.unit),
                    float(target.x), float(target.y),
                )
            return action
        return safe_action(self._attack(state, actions, cfg), state)

    def _answer_in_progress(self, state, target) -> bool:
        """Whether a card we just played is already dealing with this threat."""
        last = self._last_answer
        if last is None:
            return False
        t, unit, x, y = last
        # A new match (the clock went backwards) starts clean.
        if float(state.t) < t - 5.0:
            return False
        if float(state.t) - t > 3.0:
            return False
        if _key(target.unit) != unit:
            return False
        if dist((target.x, target.y), (x, y)) > 3.0:
            return False
        # Only hold while our answer is actually alive next to it. If it died
        # or the tap never landed, there is nothing in the lane and the
        # threat must be answered again.
        return any(
            dist((ally.x, ally.y), (target.x, target.y)) <= 4.0
            for ally in getattr(state, "allies", [])
        )

    # -- threat reading ---------------------------------------------------

    def _threats(self, state):
        """Enemies that actually threaten a tower right now."""
        out = []
        for enemy in state.enemies:
            unit = _key(enemy.unit)
            role = self._unit_role(unit)
            if enemy.y >= THREAT_ROW:
                # A win condition dropped at their bridge is already on its
                # way; reacting now is a second earlier than waiting for it
                # to cross, which is the difference between a clean defence
                # and a tower hit.
                if unit in WINCONS and enemy.y <= 19:
                    out.append(enemy)
                # Siege buildings on their half can already be hitting us.
                elif unit in SIEGE and enemy.y <= 20:
                    out.append(enemy)
                continue
            # A building cannot stand on the owner's enemy half, so a
            # building read there is arena art, not a real push.
            if role == "building" and unit not in {"goblindrill"}:
                continue
            if float(getattr(enemy, "conf", 1.0)) < 0.30:
                continue
            out.append(enemy)
        return out

    @staticmethod
    def _danger(enemy) -> float:
        unit = _key(enemy.unit)
        # Closer to our king = more dangerous.
        near = max(0.0, min(1.0, (THREAT_ROW - enemy.y) / 9.0))
        danger = 0.35 + 1.0 * near
        if unit in WINCONS:
            danger *= 1.45
        elif unit in TANKS:
            danger *= 1.2
        elif unit in SWARMS:
            danger *= 0.8
        danger *= 0.55 + 0.45 * min(1.0, float(getattr(enemy, "conf", 1.0)))
        return danger

    # -- defence ----------------------------------------------------------

    def _defend(self, state, threats, actions, cfg) -> Action | None:
        target = max(threats, key=self._danger)
        spell = self._spell_answer(state, threats, actions, cfg)
        troop = self._troop_answer(state, target, actions, cfg)
        if spell is not None and (troop is None or spell.score >= troop.score):
            return spell
        return troop

    def _spell_answer(self, state, threats, actions, cfg) -> Action | None:
        """Spend a spell only on a cluster the damage is worth."""
        need = max(2, int(cfg.get("spell_min_targets", 2) or 2))
        best: Action | None = None
        best_score = 0.0
        for action in actions:
            card = action.card
            if card.get("type") != "spell" or is_own_spell(card):
                continue
            name = _key(card["name"])
            if name in OFFENSIVE_SPELLS:
                continue
            hits = [
                t for t in threats
                if can_hit(card, t.unit)
                and dist((action.x, action.y), (t.x, t.y)) <= 2.6
            ]
            if name in GROUND_ONLY_SPELLS:
                hits = [t for t in hits if _key(t.unit) not in FLYERS]
            if not hits:
                continue
            # A spell aimed at a detection the model barely believes is how a
            # Log gets thrown at empty floor.
            if max(float(getattr(t, "conf", 1.0)) for t in hits) < 0.45:
                continue
            value = sum(self._unit_cost(t.unit) for t in hits)
            cost = float(card.get("cost", 4))
            if len(hits) < need:
                # One body is only worth a spell when the spell kills it: a
                # small swarm or a ranged support, never a full tank. Area
                # tools are never spent on a single body.
                if len(hits) != 1:
                    continue
                if name in AREA_SPELLS:
                    continue
                unit = _key(hits[0].unit)
                killable = unit in SWARMS or self._unit_role(unit) == "ranged"
                if not killable:
                    continue
                if cost > 3:
                    continue
            # Earthquake is a building answer first; on troops it needs a
            # real cluster to be worth three elixir.
            if name == "earthquake":
                building = any(
                    _key(t.unit) in SIEGE or _key(t.unit) in BUILDINGS
                    for t in hits
                )
                if not building and len(hits) < 3:
                    continue
            # The trade has to make sense: elixir killed must not be less
            # than the spell's own cost.
            if value + 0.5 < cost:
                continue
            cx = sum(t.x for t in hits) / len(hits)
            cy = sum(t.y for t in hits) / len(hits)
            # A rolling spell needs the target to be far enough forward to
            # meet it; against something already at the tower the barrel
            # arrives after the damage is done.
            if name in ROLLING_SPELLS and cy < 9.0:
                continue
            miss = dist((action.x, action.y), (cx, cy))
            if miss > 1.6:
                continue
            score = (value / cost) * (1.0 - 0.08 * miss)
            if len(hits) >= 3:
                score *= 1.15
            if score > best_score:
                action.score = score
                action.reason = f"spell {len(hits)}"
                best, best_score = action, score
        return best

    def _troop_answer(self, state, target, actions, cfg) -> Action | None:
        """The card that counters this threat, placed between it and us."""
        unit = _key(target.unit)
        is_air = target.unit in FLYERS
        unit_role = self._unit_role(unit)
        best: Action | None = None
        best_score = 0.0
        for action in actions:
            card = action.card
            if card.get("type") == "spell":
                continue
            name = _key(card["name"])
            role = card.get("role", "ranged")
            if role == "building":
                if name not in DEFENSIVE_BUILDINGS:
                    continue
            elif not can_hit(card, target.unit):
                continue
            if is_air and card.get("target") != "air_ground":
                continue
            big = unit in TANKS or unit in WINCONS or unit_role == "tank"
            # A one-elixir spirit is not a tank answer: against a mini pekka
            # or a prince it dies before it does anything worth the card.
            if role == "cycle" and big:
                continue
            # Intercept in the threat's lane, on our side of it.
            if abs(action.x - target.x) > 4.0:
                continue
            # Never ahead of the threat: that is where the card is killed
            # before it can do anything.
            if action.y > target.y + 0.2:
                continue
            behind = target.y - action.y
            if target.y >= 15.0:
                # The threat is still on their side of the river. Meet it at
                # the bridge, not back at the tower: the extra couple of
                # seconds of walking is what lets a wall breaker hit twice.
                if action.y < 12 or action.y > 15:
                    continue
            else:
                # Never hide below the king while the fight is further up
                # the lane. Tiles there are at/behind the king tower: the
                # card is out of the fight and the tap lands on the HUD.
                if target.y >= 4.0 and action.y < 3:
                    continue
                # Stay near the threat. A defender that walks for seconds is
                # elixir spent after the fight is already lost.
                max_behind = 4.5 if role in {"ranged", "building"} else 2.5
                if behind > max_behind:
                    continue
                if target.y < 4.0 and behind > 1.5:
                    continue
            d = dist((action.x, action.y), (target.x, target.y))
            ideal = IDEAL_DISTANCE.get(role, 1.5)
            # A squishy card on top of a threat is a donation, not a defence.
            # The read is also a beat old and a fast troop keeps walking, so
            # the gap has to be wider than the ideal spacing: a firecracker
            # dropped three tiles from a royal ghost is on top of it by the
            # time the tap lands.
            if role in {"ranged", "building"} and d < 1.8:
                continue
            if role in {"ranged", "cycle"}:
                if d < _squishy_gap(unit):
                    continue
                # And never beside any *other* enemy either: a second
                # attacker, or one the detector lost for a frame, deletes a
                # squishy card the moment it lands. Small bodies do not count:
                # a spirit is meant to land on a swarm.
                if any(
                    dist((action.x, action.y), (e.x, e.y))
                    < _squishy_gap(_key(getattr(e, "unit", "")))
                    for e in getattr(state, "enemies", [])
                    if _key(getattr(e, "unit", "")) not in BUILDINGS
                ):
                    continue
            # Little cards never go in front of a big card: a mini pekka or a
            # prince one-shots them. A swarm is only worth it when it lands
            # just behind the threat and surrounds it.
            if big and role == "swarm":
                if action.y > target.y - 0.3 or d > 2.2:
                    continue
            if role == "building":
                # A pull building belongs a few tiles in front of the tower,
                # not next to the threat and not at the back: the threat has
                # to walk to it while our tower keeps shooting.
                pull_y = min(11.5, max(6.0, target.y - 3.0))
                if abs(action.y - pull_y) > 1.6:
                    continue
            quality = max(0.0, 1.0 - abs(d - ideal) / 2.6)
            if quality <= 0.0:
                continue
            # Prefer the threat's lane centre: the last columns are corners a
            # troop walks around, and a building there pulls nothing.
            lane = max(0.0, 1.0 - abs(action.x - target.x) / 3.0)
            if lane <= 0.0:
                continue
            counter = self._counter(card, unit, unit_role, is_air)
            if counter <= 0.0:
                continue
            cost = float(card.get("cost", 4))
            score = (
                counter * (0.35 + 0.65 * quality) * (0.55 + 0.45 * lane)
                / (0.55 + 0.16 * cost)
            )
            if target.y <= URGENT_ROW:
                score *= 1.25
            if score > best_score:
                action.score = score
                action.reason = f"defend {target.unit}"
                best, best_score = action, score
        return best

    def _counter(self, card: dict, unit: str, unit_role: str, is_air: bool) -> float:
        """How well this card answers that unit. 0 means don't consider it."""
        name = _key(card["name"])
        role = card.get("role", "ranged")
        target_pref = self._unit_info(unit)[3]
        if (
            target_pref == "building"
            and (unit in WINCONS or unit in TANKS)
        ):
            # The win condition ignores troops and walks to the tower: only
            # a building pulls it, and only high DPS kills it in time. A
            # swarm just chips it while it takes the tower.
            if role == "building":
                return 1.9
            if name in HIGH_DPS:
                return 1.5
            if role == "swarm":
                return 0.35
            return 0.55
        if role == "building":
            # A pulled win condition is the classic building answer.
            if unit in WINCONS or unit in TANKS:
                return 1.5
            if unit in SWARMS:
                return 0.65
            return 0.9
        if unit in SWARMS:
            if name in SPLASH:
                return 1.9
            if role == "swarm":
                return 0.65
            return 1.0
        if unit in TANKS or unit_role == "tank":
            if name in HIGH_DPS:
                return 1.9
            if role == "swarm":
                return 1.5
            if name in SPLASH:
                return 0.9
            return 0.85
        if unit in WINCONS:
            if name in HIGH_DPS:
                return 1.7
            if role == "swarm":
                return 1.4
            if name in SPLASH:
                return 0.95
            return 1.05
        if is_air:
            return 1.5 if name in AIR_DEFENCE else 0.85
        # An ordinary support troop: efficient single-target or a swarm.
        if name in HIGH_DPS or role == "swarm":
            return 1.25
        if name in SPLASH:
            return 1.1
        return 1.0

    # -- attack timing ----------------------------------------------------

    def _attack(self, state, actions, cfg) -> Action | None:
        elixir = float(state.elixir)
        double = float(state.t) >= DOUBLE_ELIXIR_AT

        enemy_elixir = float(getattr(state, "enemy_elixir", 0.0) or 0.0)
        # A bottomed-out estimate is not proof they are broke: it usually
        # means our own units were counted as theirs. Treat it as neutral.
        if enemy_elixir < 2.0:
            enemy_elixir = UNKNOWN_ENEMY_ELIXIR
        advantage = elixir - enemy_elixir

        lead = None
        for ally in state.allies:
            unit = _key(ally.unit)
            if ally.y < 12.0:
                continue
            # A lone firecracker at the bridge is not a push worth feeding.
            # Only a body that can absorb or deal real damage is.
            if unit in TANKS or unit in WINCONS or self._unit_cost(unit) >= 4:
                if lead is None or ally.y > lead.y:
                    lead = ally
        counterpush = lead is not None

        # A nearly full bar can't be banked: that is the moment to commit to
        # a real push, not another lap of cycling. Below that, wait for a
        # counterpush or a real elixir lead, which is how a patient player
        # plays: elixir spent on a push that dies is elixir not there for the
        # next defence.
        full = elixir >= 9.5
        can_attack = (
            full
            or (counterpush and elixir >= 6.5)
            or (advantage >= 2.5 and elixir >= 7.5)
            or (double and advantage >= 1.0 and elixir >= 8.0)
        )
        if not can_attack:
            return None

        best: Action | None = None
        best_score = 0.0
        for action in actions:
            card = action.card
            if card.get("type") == "spell":
                name = _key(card["name"])
                cost = float(card.get("cost", 3) or 3)
                if is_own_spell(card):
                    # A buff spell (Rage/Clone/Heal/Warmth) is only worth it on
                    # a real own push: at least two of our bodies clustered
                    # around the lead. Never at the back on a lone troop.
                    if not counterpush or lead is None:
                        continue
                    near = [
                        a for a in state.allies
                        if dist((action.x, action.y), (a.x, a.y)) <= 2.4
                    ]
                    if len(near) < 2:
                        continue
                    if dist((action.x, action.y), (lead.x, lead.y)) > 3.2:
                        continue
                    value = sum(
                        self._unit_cost(a.unit) for a in near
                    ) / max(1.0, cost)
                    if len(near) >= 3:
                        value *= 1.15
                    if value > best_score:
                        action.score = value
                        action.reason = f"support {len(near)}"
                        best, best_score = action, value
                    continue
                if name in OFFENSIVE_SPELLS:
                    # Graveyard / Goblin Barrel only onto a live enemy tower,
                    # and only as part of a real push or a big elixir lead.
                    if action.y < 15:
                        continue
                    centres = _enemy_tower_centres(state.tower_hp)
                    if not any(
                        dist((action.x, action.y), c) <= 2.5 for c in centres
                    ):
                        continue
                    if not (counterpush or full or advantage >= 2.0):
                        continue
                    value = 2.4
                    if counterpush:
                        value *= 1.2
                    if double:
                        value *= 1.1
                    if value > best_score:
                        action.score = value
                        action.reason = "attack spell"
                        best, best_score = action, value
                    continue
                # Plain damage spells are defence answers; _spell_answer owns
                # them so they are never thrown at a tower for chip.
                continue
            role = card.get("role", "ranged")
            name = _key(card["name"])
            if role == "building":
                # Only siege in a bridge position can hit their tower; a
                # spawner or a siege building at the back is elixir thrown
                # away.
                if name not in SIEGE or not (11 <= action.y <= 14):
                    continue
            if not counterpush and role not in {"tank", "wincon"}:
                # Leading a push with a support troop just feeds their tower.
                continue
            if role in {"ranged", "cycle"}:
                # Never drop a squishy card into a defender's lap: it dies
                # before its first shot.
                if any(
                    dist((action.x, action.y), (e.x, e.y))
                    < max(1.8, _squishy_gap(_key(getattr(e, "unit", ""))))
                    for e in getattr(state, "enemies", [])
                    if _key(getattr(e, "unit", "")) not in BUILDINGS
                ):
                    continue
            value = score_attack(action, state, cfg)
            if value <= 0.0:
                continue
            if counterpush and lead is not None:
                if role not in {"tank", "wincon"}:
                    # Support goes behind the surviving lead, close enough
                    # to actually cover it.
                    if lead.y - action.y > 4.5:
                        continue
                if abs(action.x - lead.x) <= 3.0 and action.y <= lead.y:
                    value *= 1.2
            if value > best_score:
                action.score = value
                action.reason = "attack"
                best, best_score = action, value
        if best is not None:
            return best
        if full:
            # Full bar and nothing worth pushing with: cycle safely rather
            # than stand at ten elixir.
            return self._cycle_play(actions)
        return None

    def _cycle_play(self, actions) -> Action | None:
        """Cheapest *troop*, placed safely behind the king.

        Spells are explicitly excluded. Cycling a spell at the back is the
        bug that put Vines on our own king: a spell has no body, so "behind
        the king" is just elixir thrown away.
        """
        best: Action | None = None
        best_key: tuple[float, float] | None = None
        for action in actions:
            card = action.card
            if card.get("type") == "spell" or is_own_spell(card):
                continue
            cost = float(card.get("cost", 4))
            if cost > 3:
                continue
            behind = dist((action.x, action.y), (8.5, 3.0))
            key = (cost, behind)
            if best_key is None or key < best_key:
                best, best_key = action, key
        if best is not None:
            best.score = 0.2
            best.reason = "cycle"
        return best

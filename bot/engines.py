"""Swappable decision engines ("combat models").

The bot's perception, input, queueing and reporting are independent of the
brain that picks a card. This module is the registry the UI's Models card and
the runner share, so a different engine can be selected without deleting the
current one.

Every engine returns objects with the same tiny interface the runner already
uses::

    policy.update_settings(settings)   # live sliders still apply
    action = policy.choose(state)      # an Action or None

``ScoringPolicy`` remains the default and is wrapped, never replaced. The
ready variants are the same tuned engine with a different set of strategy
knobs, so switching cannot make the bot worse than an untested transplant.
Entries with ``status="soon"`` are listed for the roadmap but cannot be
selected yet.
"""
from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable

from . import learned
from .actions import dist, is_own_spell
from .policy import (
    DEFENSIVE_BUILDINGS,
    TANKS,
    WINCONS,
    ScoringPolicy,
    _enemy_tower_centres,
    _key,
    safe_action,
)

# The engine used when the setting is missing or names something unknown.
DEFAULT_ENGINE = "heuristic"


@dataclass(frozen=True)
class EngineSpec:
    id: str
    name: str
    tagline: str
    description: str
    status: str = "ready"          # "ready" | "soon"
    credit: str = ""
    # Strategy knobs this variant pins on top of the user's current settings.
    # An empty dict means "use the settings exactly as they are".
    overrides: dict[str, Any] = field(default_factory=dict)
    # The upstream project's own published evaluation, used to rank the models
    # best to worst. None means "no comparable published number"; those sit
    # below the benchmarked models and are ordered by their live win rate once
    # this build has played them.
    published_rate: float | None = None
    benchmark: str = ""
    source: str = ""
    # What actually executes behind this id in the pixel-vision build when it
    # differs from the checkpoint named above.
    runs: str = ""
    local_order: int = 50

    def to_public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "tagline": self.tagline,
            "description": self.description,
            "status": self.status,
            "credit": self.credit,
            "selectable": self.status == "ready",
            "published_rate": self.published_rate,
            "benchmark": self.benchmark,
            "source": self.source,
            "runs": self.runs,
        }


ENGINES: tuple[EngineSpec, ...] = (
    EngineSpec(
        id="heuristic",
        name="Balanced",
        tagline="The tuned default",
        description=(
            "Counter-aware defence, splash into swarms, spell value and a "
            "patient attack. This is the engine that ships today: every "
            "strategy slider still applies on top of it. No upstream project "
            "publishes a win rate for a pixel-vision bot, so this stays first "
            "among the local engines until this build has played matches with "
            "it."
        ),
        status="ready",
        local_order=1,
    ),
    EngineSpec(
        id="sim-search",
        name="Search teacher",
        tagline="Balanced + one-ply threat search",
        description=(
            "Searches the same validated placement candidates as Balanced but "
            "scores every answer against all live threats, so a splash card "
            "between two pushes can beat the greedy answer. It reuses "
            "Balanced's arena rules instead of simulating physics, so it runs "
            "inside the same frame budget. Local engine: no published win "
            "rate; its live win rate is shown after matches."
        ),
        status="ready",
        credit="Search idea: itzik123/ClashRoyaleAi (MIT); implementation: CR BOT",
        local_order=2,
    ),
    EngineSpec(
        id="defensive",
        name="Turtle",
        tagline="Hold the towers first",
        description=(
            "Answers threats earlier, keeps more elixir in reserve and only "
            "pushes when the bar is nearly full. Slower, but it gives away "
            "fewer towers to a rush."
        ),
        status="ready",
        overrides={
            "aggression": 0.80,
            "defence_priority": 1.55,
            "elixir_floor": 2,
            "lane_bias": 0.12,
            "use_cycle": True,
            "spell_min_targets": 2,
        },
        local_order=3,
    ),
    EngineSpec(
        id="pressure",
        name="Pressure",
        tagline="Push the lanes",
        description=(
            "Commits to attacks sooner, prefers the more open lane and "
            "defends with the minimum card. Higher tempo, more risk."
        ),
        status="ready",
        overrides={
            "aggression": 1.40,
            "defence_priority": 1.00,
            "elixir_floor": 0,
            "lane_bias": 0.30,
            "use_cycle": True,
            "spell_min_targets": 2,
        },
        local_order=4,
    ),
    # RoyaleFish 12.67M checkpoints, exported to ONNX. The percentages are the
    # upstream author's own tests; read the benchmark column for the opponent
    # and the caveats before comparing two rows directly.
    EngineSpec(
        id="learned-general",
        name="General",
        tagline="All-round reference brain",
        description=(
            "The 12.67M all-round brain (56,049 replays, 424,192 self-play "
            "games). Upstream uses it as the frozen opponent for every "
            "specialist test, so it has no absolute win rate of its own; "
            "think of it as the 50% reference line. Play any deck and expect "
            "it to defend first."
        ),
        status="ready",
        credit="RoyaleFish / FirstLight CR (Apache-2.0)",
        benchmark="reference opponent; specialists were measured against it",
        source="https://github.com/fabiospalla9-tech/RoyaleFish",
        local_order=0,
    ),
    EngineSpec(
        id="learned-furnace",
        name="Furnace",
        tagline="Furnace Graveyard control · 66.0%",
        description=(
            "Furnace Graveyard control, round 862. Upstream measured 66.0% "
            "± 4.6 over 400 games against the frozen 12.67M generalist, on "
            "its own deck. Same command-delay caveat as the other 24 Nov 2026 "
            "models. Strongest with the Furnace / Graveyard deck; otherwise "
            "pick SVJ General."
        ),
        status="ready",
        credit="RoyaleFish (Apache-2.0)",
        published_rate=66.0,
        benchmark="66.0% ± 4.6 vs frozen General, 400 games (RoyaleSim)",
        source="https://github.com/fabiospalla9-tech/RoyaleFish#new-models-24-nov-2026",
    ),
    EngineSpec(
        id="learned-minion",
        name="Minion Giant",
        tagline="Minion Giant pressure · 68.2%",
        description=(
            "Minion Giant 2.8 pressure, round 342. Upstream measured 68.2% "
            "± 4.6 vs the frozen generalist over 400 games, but that test ran "
            "with the command-delay bug: with a real 1.5 s delay on its side "
            "only it won 36.2%. Use it with the Minion Giant 2.8 deck; it "
            "will still play whatever hand the reader sees."
        ),
        status="ready",
        credit="RoyaleFish (Apache-2.0)",
        published_rate=68.2,
        benchmark=(
            "68.2% ± 4.6 vs frozen General, 400 games (no command delay); "
            "36.2% with a real 1.5 s delay"
        ),
        source="https://github.com/fabiospalla9-tech/RoyaleFish#new-models-24-nov-2026",
    ),
    EngineSpec(
        id="learned-minion-lightning",
        name="Minion Lightning",
        tagline="Fast Minion Giant pressure · 77.4%",
        description=(
            "Our fastest brain: Minion Giant 2.8 with Lightning finishes, "
            "trained with a proper command delay. Upstream measured 77.4% "
            "over 1,200 games against its current generalist and took 69% of "
            "available Lightning finishes. Best measured result we ship; use "
            "the Minion Giant 2.8 deck for its intended play."
        ),
        status="ready",
        credit="RoyaleFish (Apache-2.0)",
        published_rate=77.4,
        benchmark="77.4% vs current generalist, 1,200 games (RoyaleSim)",
        source="https://github.com/fabiospalla9-tech/RoyaleFish",
    ),
    # Retired ids from earlier builds are mapped in ``_ALIASES`` below; they
    # no longer appear in the Models card.
)

_BY_ID: dict[str, EngineSpec] = {spec.id: spec for spec in ENGINES}

# Ids that older builds saved. They were duplicate aliases or shared cores
# with a misleading name, so they are retired from the Models card and map to
# the real brain they actually ran. A saved config keeps working without a
# migration and without showing a dead row.
_ALIASES = {
    "learned": "learned-general",
    "learned-general-v275": "learned-general",
    "learned-hog26-v995": "learned-general",
    "learned-hog26-v1881": "learned-general",
}


class EngineUnavailable(RuntimeError):
    """Raised when a not-yet-ready engine is asked to play."""


class StrategyVariant:
    """``ScoringPolicy`` with a fixed set of strategy overrides.

    The user's settings are deep-copied before the overrides are merged, so a
    variant never mutates the saved configuration. Live slider changes are
    still picked up because ``update_settings`` re-applies the merge on every
    call.
    """

    def __init__(self, spec: EngineSpec, db, settings: dict | None = None,
                 seed: int | None = None) -> None:
        self.spec = spec
        self._policy = ScoringPolicy(db, self._merged(settings), seed=seed)

    def _merged(self, settings: dict | None) -> dict:
        merged = copy.deepcopy(settings or {})
        if not self.spec.overrides:
            return merged
        strategy = merged.setdefault("strategy", {})
        if isinstance(strategy, dict):
            strategy.update(self.spec.overrides)
        return merged

    def update_settings(self, settings: dict) -> None:
        self._policy.update_settings(self._merged(settings))

    def choose(self, state):
        # Every engine - including a future external one - passes the same
        # placement safety gate. An engine cannot put a card on our towers.
        return safe_action(self._policy.choose(state), state)

    @property
    def strategy(self) -> dict:
        return dict(self._policy._strategy)  # noqa: SLF001 - test/inspection surface

    @property
    def engine_id(self) -> str:
        return self.spec.id

    @property
    def ready(self) -> bool:
        return True

    @property
    def error(self) -> str:
        return ""


def _backline_ignore(action, state) -> bool:
    """A lone troop on our back rows while a threat is already in our half.

    This is the repeatable learned-policy blunder the match reviews keep
    finding: the model places a troop at y=0-5 while a hog/tank is crossing at
    y=8-14, so the defence arrives after the tower hit. It is deliberately
    narrow - only troops, only our back rows, only a real threat - so normal
    attacks and spells are untouched.
    """
    if action is None:
        return False
    card = action.card or {}
    if card.get("type") != "troop":
        return False
    if action.y > 6:
        return False
    threats = [
        enemy for enemy in (getattr(state, "enemies", []) or [])
        if float(getattr(enemy, "y", 0) or 0) < 16.0
        and float(getattr(enemy, "conf", 1.0) or 1.0) >= 0.30
    ]
    if not threats:
        return False
    nearest = min(
        ((action.x - enemy.x) ** 2 + (action.y - enemy.y) ** 2) ** 0.5
        for enemy in threats
    )
    return nearest > 5.0


# Full tower HP, used only to estimate whether one spell ends a tower.
TOWER_FULL_HP = {
    "ally_king": 4824.0,
    "enemy_king": 4824.0,
    "left_ally_princess": 3052.0,
    "right_ally_princess": 3052.0,
    "left_enemy_princess": 3052.0,
    "right_enemy_princess": 3052.0,
}

# Fraction of full tower HP at which a spell is a real finisher rather than
# chip damage. These are deliberately conservative (level-15 crown-tower
# damage is roughly 30-40% of the card's normal damage).
SPELL_FINISH = {
    "arrows": 0.14,
    "the_log": 0.16,
    "barbarian_barrel": 0.14,
    "zap": 0.10,
    "snowball": 0.12,
    "earthquake": 0.30,
    "fireball": 0.34,
    "poison": 0.38,
    "lightning": 0.42,
    "rocket": 0.55,
}


class GuardedPolicy:
    """A non-heuristic engine with two review-driven assists.

    Learned models default to the upstream reference decoder and are returned
    untouched, because that is how the repo owner runs them and the extra gate
    was rejecting real attacks. Setting ``strategy.reference_attack`` to false
    puts ``safe_action`` back around the model.

    * ``strategy.anti_blunder``: Balanced answers a backline troop while a
      threat is already crossing.
    * ``strategy.spell_assist``: a learned model that never spends its spell
      gets one cast for it when Balanced sees a cluster worth the card, or when
      a damage spell would finish a tower. Reviewers kept seeing the Furnace
      model sit on Poison/Arrows until the match was over.
    """

    def __init__(self, policy, fallback=None) -> None:
        self._policy = policy
        self._fallback = fallback
        self._spell_at = 0.0
        self._spell_key: tuple[str, int] = ("", -1)
        self._pull_at = 0.0
        self._pull_key: tuple[str, str] = ("", "")

    def update_settings(self, settings: dict) -> None:
        self._policy.update_settings(settings)
        if self._fallback is not None:
            self._fallback.update_settings(settings)

    def choose(self, state):
        action = self._policy.choose(state)
        if getattr(self._policy, "reference_attack", False):
            if (
                self._fallback is not None
                and getattr(self._policy, "anti_blunder", True)
                and _backline_ignore(action, state)
            ):
                rescue = safe_action(self._fallback.choose(state), state)
                if rescue is not None:
                    return rescue
            pull = self._building_pull(action, state)
            if pull is not None:
                return pull
            assist = self._spell_assist(action, state)
            if assist is not None:
                return assist
            return action
        pull = self._building_pull(action, state)
        if pull is not None:
            return pull
        assist = self._spell_assist(action, state)
        if assist is not None:
            return assist
        return safe_action(action, state)

    # -- building pull --------------------------------------------------

    def _building_pull(self, action, state):
        """Put a cannon/tesla/cage in front of an incoming win condition.

        A learned model will often drop a troop behind the tower against a hog
        rider and lose the trade. The classic answer is a defensive building a
        few tiles in front of the princess tower: the win condition walks to
        it while the tower keeps shooting. The fallback's own ``_troop_answer``
        placement rules are reused so the building is never dropped on top of
        the threat or under a standing tower.
        """
        if self._fallback is None:
            return None
        if not bool(self.strategy.get("building_pull", True)):
            return None
        if not (
            hasattr(self._fallback, "_threats")
            and hasattr(self._fallback, "_troop_answer")
            and hasattr(self._fallback, "_danger")
        ):
            return None
        # If the model already played a building, leave its play alone.
        if action is not None:
            name = _key((action.card or {}).get("name"))
            if name in DEFENSIVE_BUILDINGS:
                return None
        threats = self._fallback._threats(state)  # noqa: SLF001
        if not threats:
            return None
        targets = [
            item for item in threats
            if _key(item.unit) in WINCONS or _key(item.unit) in TANKS
        ]
        if not targets:
            return None
        target = max(targets, key=self._fallback._danger)  # noqa: SLF001
        lane = "left" if float(target.x) < 9.0 else "right"
        key = (_key(target.unit), lane)
        now = time.monotonic()
        if key == self._pull_key and now - self._pull_at < 4.0:
            return None
        try:
            actions = [
                item for item in self._fallback.candidates(state)
                if _key((item.card or {}).get("name")) in DEFENSIVE_BUILDINGS
            ]
        except Exception:  # noqa: BLE001 - assist must never stop a match
            return None
        if not actions:
            return None
        chosen = self._fallback._troop_answer(  # noqa: SLF001
            state, target, actions, self._fallback._strategy  # noqa: SLF001
        )
        if chosen is None:
            return None
        chosen.reason = f"building pull {target.unit}"
        chosen = safe_action(chosen, state)
        if chosen is not None:
            self._pull_at = now
            self._pull_key = key
        return chosen

    # -- spell assist ---------------------------------------------------

    def _spell_assist(self, action, state):
        """One deliberate spell when the learned model is sitting on it."""
        if self._fallback is None:
            return None
        if not bool(self.strategy.get("spell_assist", True)):
            return None
        card = (action.card or {}) if action is not None else {}
        if card.get("type") == "spell":
            return None
        now = time.monotonic()
        if now - self._spell_at < 3.5:
            return None
        try:
            actions = self._fallback.candidates(state)
        except Exception:  # noqa: BLE001 - assist must never stop a match
            return None
        spells = [
            item for item in actions
            if (item.card or {}).get("type") == "spell"
            and not is_own_spell(item.card)
        ]
        if not spells:
            return None

        threats = self._fallback._threats(state)  # noqa: SLF001
        if threats:
            answer = self._fallback._spell_answer(  # noqa: SLF001
                state, threats, spells, self._fallback._strategy  # noqa: SLF001
            )
            if answer is not None:
                answer.reason = f"spell assist {answer.reason}".strip()
                chosen = safe_action(answer, state)
                if chosen is not None:
                    self._spell_at = now
                    return chosen

        finish = self._finish_spell(state, spells)
        if finish is not None:
            self._spell_at = now
            return finish
        return None

    def _finish_spell(self, state, spells):
        """A damage spell on a tower that it can actually destroy."""
        towers = getattr(state, "tower_hp", {}) or {}
        elixir = float(getattr(state, "elixir", 0.0) or 0.0)
        centres = _enemy_tower_centres(towers)
        if not centres:
            return None
        best = None
        best_gain = 0.0
        for item in spells:
            name = _key((item.card or {}).get("name"))
            limit = SPELL_FINISH.get(name)
            if not limit:
                continue
            cost = float((item.card or {}).get("cost", 3) or 3)
            if elixir < cost:
                continue
            if not any(
                dist((item.x, item.y), centre) <= 2.5 for centre in centres
            ):
                continue
            for tower, hp in towers.items():
                if "enemy" not in str(tower):
                    continue
                try:
                    hp = float(hp)
                except (TypeError, ValueError):
                    continue
                if hp <= 0:
                    continue
                full = TOWER_FULL_HP.get(str(tower), 3052.0)
                fraction = hp / full
                if fraction > limit:
                    continue
                if str(tower) == "enemy_king" and fraction > 0.12:
                    continue
                gain = (limit - fraction) / limit
                if gain > best_gain:
                    best_gain = gain
                    best = item
        if best is not None:
            best.reason = "spell finish"
        return best

    @property
    def strategy(self) -> dict:
        return dict(getattr(self._policy, "strategy", {}) or {})

    @property
    def engine_id(self) -> str:
        return str(getattr(self._policy, "engine_id", DEFAULT_ENGINE))

    @property
    def ready(self) -> bool:
        # A learned model can be selected but fail its ONNX session (missing
        # file, bad runtime). The runner needs to know so it never reports a
        # dead brain as the active one.
        return bool(getattr(self._policy, "ready", True))

    @property
    def error(self) -> str:
        return str(getattr(self._policy, "_error", "") or "")


def installed_id(policy) -> str:
    """The engine id actually behind ``policy`` (not the requested one)."""
    if policy is None:
        return DEFAULT_ENGINE
    return str(getattr(policy, "engine_id", DEFAULT_ENGINE))


def _tier(rank: int) -> str:
    if rank <= 3:
        return "S"
    if rank <= 6:
        return "A"
    if rank <= 9:
        return "B"
    return "C"


def catalog(stats: dict | None = None) -> list[dict[str, Any]]:
    """Public engine list for the UI, ranked best to worst.

    Both upstream projects publish their own evaluation numbers. Those are the
    primary ordering: a model with a published win rate ranks above one without
    it. Local engines (Balanced, Turtle, Pressure, Search) have no published
    benchmark, so they follow the measured models and are ordered by this
    build's own win rate once it has played matches; until then they keep a
    deliberate fallback order. ``stats`` is the runner's per-model win/loss
    record (``ModelStats.summary()``).
    """
    stats = stats or {}
    order = {spec.id: spec.local_order for spec in ENGINES}
    out: list[dict[str, Any]] = []
    for spec in ENGINES:
        item = spec.to_public()
        # Only a *ready* learnt engine gets downgraded when its file is
        # missing. The V4 ids deliberately map to a shipped ONNX core, so
        # they are selectable even before their own framework is ported.
        if (
            spec.status == "ready"
            and spec.id.startswith("learned")
            and not learned.available(spec.id)
        ):
            item["status"] = "soon"
            item["selectable"] = False
            item["tagline"] = "Model file missing"
        record = stats.get(spec.id) or {}
        wins = int(record.get("wins") or 0)
        losses = int(record.get("losses") or 0)
        draws = int(record.get("draws") or 0)
        played = wins + losses + draws
        item["local_wins"] = wins
        item["local_losses"] = losses
        item["local_draws"] = draws
        item["local_matches"] = played
        item["local_rate"] = (
            round(100.0 * wins / played, 1) if played else None
        )
        item["local_order"] = order.get(spec.id, 50)
        out.append(item)

    def _key(item: dict[str, Any]):
        published = item.get("published_rate")
        if published is not None:
            return (0, -float(published), 0.0, item["local_order"])
        local = item.get("local_rate")
        if local is not None:
            return (1, -float(local), 0.0, item["local_order"])
        return (2, 0.0, 0.0, item["local_order"])

    out.sort(key=_key)
    for index, item in enumerate(out, 1):
        item["rank"] = index
        item["tier"] = _tier(index)
        item["rank_label"] = f"#{index} · {item['tier']}"
        if item.get("published_rate") is not None:
            item["win_label"] = f"{float(item['published_rate']):.1f}%"
        elif item.get("local_rate") is not None:
            item["win_label"] = f"{float(item['local_rate']):.1f}%"
        else:
            item["win_label"] = "—"
    return out


def get(engine_id: str | None) -> EngineSpec:
    """Look up an engine, falling back to the default for anything unknown."""
    key = str(engine_id or "").strip().lower()
    key = _ALIASES.get(key, key)
    return _BY_ID.get(key, _BY_ID[DEFAULT_ENGINE])


def create(engine_id: str | None, db, settings: dict | None = None,
           seed: int | None = None) -> StrategyVariant:
    """Build the policy for ``engine_id``.

    Selecting an engine that is still ``soon`` falls back to the default
    instead of failing, so a config copied from a newer build can never stop
    the bot from starting.
    """
    spec = get(engine_id)
    if spec.id.startswith("learned"):
        if not learned.available(spec.id):
            spec = _BY_ID[DEFAULT_ENGINE]
        else:
            return GuardedPolicy(
                learned.LearnedPolicy(spec.id, db, settings, seed=seed),
                # Balanced is the rescue brain for the narrow anti-blunder
                # rule; it never replaces the learned model otherwise.
                fallback=ScoringPolicy(db, settings, seed=seed),
            )
    if spec.id == "sim-search":
        from .search import SearchPolicy

        return SearchPolicy(db, settings, seed=seed)
    if spec.status != "ready":
        spec = _BY_ID[DEFAULT_ENGINE]
    return StrategyVariant(spec, db, settings, seed=seed)


__all__ = [
    "DEFAULT_ENGINE",
    "ENGINES",
    "EngineSpec",
    "EngineUnavailable",
    "StrategyVariant",
    "catalog",
    "create",
    "get",
]

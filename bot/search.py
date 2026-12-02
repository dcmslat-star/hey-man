"""One-ply search engine ("Search teacher").

Balanced answers the single most dangerous threat. This engine searches the
same validated candidate set but scores every answer against *all* live
threats, so a card that covers two lanes (a splash troop between a hog and a
skeleton push, a spell over a cluster) can beat the greedy answer.

The search is deliberately shallow. It reuses ``ScoringPolicy``'s placement
rules - the ones hardened against the real arena art and tower geometry - and
adds an explicit value pass over the threat list instead of inventing a physics
simulator. That keeps it safe to run at 2.5 fps on the same frame budget as
Balanced while still making a different decision on split pushes.

Credit: the search idea comes from itzik123/ClashRoyaleAi (MIT); this is an
independent, heuristic implementation for the pixel-vision build.
"""
from __future__ import annotations

from .actions import can_hit, dist
from .policy import ScoringPolicy, _key, safe_action
from .units_catalog import FLYERS


class SearchPolicy:
    """Balanced plus a lookahead over every threat, not just the nearest."""

    engine_id = "sim-search"

    def __init__(self, db, settings: dict | None = None, seed: int | None = None) -> None:
        self._settings = settings or {}
        self._policy = ScoringPolicy(db, self._merged(settings), seed=seed)

    def _merged(self, settings: dict | None) -> dict:
        return settings or {}

    # -- interface ------------------------------------------------------

    def update_settings(self, settings: dict) -> None:
        self._settings = settings or {}
        self._policy.update_settings(self._merged(settings))

    @property
    def strategy(self) -> dict:
        return dict(self._policy._strategy)  # noqa: SLF001 - inspection surface

    @property
    def ready(self) -> bool:
        return True

    @property
    def error(self) -> str:
        return ""

    # -- search ---------------------------------------------------------

    def choose(self, state):
        actions = self._policy.candidates(state)
        if not actions:
            return None

        threats = self._policy._threats(state)  # noqa: SLF001
        if not threats:
            return safe_action(self._policy.choose(state), state)

        cfg = self._policy._strategy  # noqa: SLF001
        # Ignore threats a card we just played is already fighting; otherwise
        # the search doubles up on the same push exactly like the greedy
        # policy used to.
        live = [
            threat for threat in threats
            if not self._policy._answer_in_progress(state, threat)  # noqa: SLF001
        ]
        if not live:
            return None

        ranked = sorted(live, key=ScoringPolicy._danger, reverse=True)  # noqa: SLF001
        options = []
        for threat in ranked[:3]:
            answer = self._policy._troop_answer(state, threat, actions, cfg)  # noqa: SLF001
            if answer is not None:
                options.append(answer)
        spell = self._policy._spell_answer(state, live, actions, cfg)  # noqa: SLF001
        if spell is not None:
            options.append(spell)

        if not options:
            return safe_action(self._policy.choose(state), state)

        best = max(options, key=lambda action: self._value(action, live))
        best.score = self._value(best, live)
        best.reason = f"search {best.reason}".strip()
        chosen = safe_action(best, state)
        if chosen is None:
            return safe_action(self._policy.choose(state), state)
        return chosen

    def _value(self, action, threats) -> float:
        """Total expected value of one action across the live threat list."""
        card = action.card or {}
        cost = float(card.get("cost", 3))
        total = 0.0
        for threat in threats:
            danger = ScoringPolicy._danger(threat)  # noqa: SLF001
            unit = _key(threat.unit)
            is_air = threat.unit in FLYERS
            if card.get("type") == "spell":
                if not can_hit(card, threat.unit):
                    continue
                if dist((action.x, action.y), (threat.x, threat.y)) > 2.6:
                    continue
                killed = self._policy._unit_cost(threat.unit)  # noqa: SLF001
                total += danger * min(1.6, killed / max(1.0, cost))
                continue
            if not can_hit(card, threat.unit):
                continue
            gap = dist((action.x, action.y), (threat.x, threat.y))
            # Coverage decays with distance: a card two tiles behind the
            # threat arrives in time, one seven tiles away does not.
            reach = 1.0 if gap <= 3.0 else max(0.0, 1.0 - (gap - 3.0) / 6.0)
            if reach <= 0.0:
                continue
            role = self._policy._unit_role(unit)  # noqa: SLF001
            counter = self._policy._counter(card, unit, role, is_air)  # noqa: SLF001
            total += danger * counter * (0.45 + 0.55 * reach)
        # Small efficiency penalty: a four-elixir answer is only better than a
        # two-elixir one when it actually covers more of the push.
        total -= 0.05 * cost
        # Keep the greedy score as a tiebreak so equal-value tiles still
        # respect lane/edge quality.
        return total + 0.01 * float(action.score)


__all__ = ["SearchPolicy"]

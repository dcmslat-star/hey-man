"""One decision frame."""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class HandCard:
    slot: int
    name: str | None
    center: tuple[int, int]
    cost: int = 99
    confident: bool = True

    @property
    def affordable(self) -> bool:
        return self.name is not None and self.confident


@dataclass
class GameState:
    t: float
    elixir: int
    hand: list[HandCard] = field(default_factory=list)
    next_card: str | None = None
    allies: list = field(default_factory=list)
    enemies: list = field(default_factory=list)
    tower_hp: dict[str, float] = field(default_factory=dict)
    enemy_elixir: float = 0.0
    opponent_cards: list[str] = field(default_factory=list)
    opponent_plays: list[dict] = field(default_factory=list)
    deck: list[str] = field(default_factory=list)
    deck_complete: bool = False
    reason: str = ""
    in_battle: bool = True
    # Seconds since this match began (0 outside a match). The learned policy
    # uses it for the match clock and the double-elixir flag.
    match_t: float = 0.0

    def affordable(self) -> list[HandCard]:
        # ``confident`` means the card is drawn in colour, which is the game's
        # own "you can play this now" signal. It is more reliable than the
        # elixir estimate, which can read a beat low.
        return [h for h in self.hand if h.name and h.confident]

    def summary(self) -> dict:
        return {
            "t": round(self.t, 2),
            "in_battle": self.in_battle,
            "elixir": self.elixir,
            "enemy_elixir": round(self.enemy_elixir, 1),
            "hand": [{"card": h.name, "cost": h.cost} for h in self.hand],
            "next": self.next_card,
            "affordable": [h.name for h in self.affordable()],
            "opponent_cards": self.opponent_cards,
            "opponent_plays": self.opponent_plays,
            "deck": self.deck,
            "deck_complete": self.deck_complete,
            "reason": self.reason,
            "towers": {k: round(v, 1) for k, v in self.tower_hp.items()},
            "enemies": [
                {"unit": t.unit, "x": round(t.x, 1), "y": round(t.y, 1),
                 "hits": t.hits, "conf": round(t.conf, 2)}
                for t in self.enemies
            ],
            "allies": [
                {"unit": t.unit, "x": round(t.x, 1), "y": round(t.y, 1)}
                for t in self.allies
            ],
        }

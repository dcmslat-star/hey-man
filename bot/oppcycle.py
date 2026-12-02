"""Opponent cycle tracking: hand, next card and elixir over time.

Clash Royale hands are a queue of eight cards: four in hand and four behind
them. When a card is played it goes to the back of the queue and the front
card comes into hand. That makes two things knowable from the play order
alone:

  * the four cards played most recently are the four at the back of the
    queue, so they are *not* in hand;
  * once four plays have been seen this cycle, the card played four plays
    ago is the one that will be drawn next.

Both deductions only become exact once all eight of their cards are known;
until then the tracker shows the cards it is sure about and leaves the rest
as unknown instead of guessing.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .oppdeck import DOUBLE_ELIXIR_AT, SECONDS_PER_ELIXIR

DECK_SIZE = 8
HAND_SIZE = 4
# Elixir samples: one per second, kept for the last two minutes of a match.
HISTORY_SECONDS = 120.0
HISTORY_STEP = 1.0


@dataclass
class Cycle:
    hand: list[str | None] = field(default_factory=list)
    next: str | None = None
    known: int = 0
    unseen: int = DECK_SIZE
    elixir: float = 0.0
    # Elixir per second they generate: the UI uses it to tick the gauge
    # between snapshots instead of freezing on each capture.
    elixir_rate: float = 0.0
    history: list[dict] = field(default_factory=list)
    complete: bool = False


class OpponentCycleTracker:
    """Turns the opponent deck reader's play log into a cycle view."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self._history: list[dict] = []
        self._sample_at = 0.0
        self._match_t = 0.0
        self._elixir = 0.0

    def update(
        self,
        plays: list[dict],
        deck: list[str],
        elixir: float,
        t: float,
        in_battle: bool,
    ) -> dict:
        if not in_battle:
            # Between matches: forget the last match's cycle so the view does
            # not claim a hand that no longer exists. The pictures stay on
            # disk until the next battle starts.
            self.reset()
            return Cycle(hand=[None] * HAND_SIZE).__dict__

        # A new battle restarts the match clock, which is the signal to start
        # a fresh cycle even before any play is seen.
        if t < self._match_t - 1.0:
            self.reset()
        self._match_t = t

        self._elixir = float(elixir or 0.0)
        if not self._history or t - self._sample_at >= HISTORY_STEP:
            self._sample_at = t
            self._history.append({"t": round(t, 1), "e": round(self._elixir, 1)})
            cutoff = t - HISTORY_SECONDS
            if self._history and self._history[0]["t"] < cutoff:
                self._history = [p for p in self._history if p["t"] >= cutoff]

        cards = list(dict.fromkeys(deck or []))
        recent = [str(p.get("card") or "") for p in plays[-HAND_SIZE:]]
        recent = [c for c in recent if c]
        known = len(cards)
        unseen = max(0, DECK_SIZE - known)

        # The four most recent plays are at the back of their queue, so they
        # are out of hand. Only once four plays have been seen does that
        # leave exactly four cards: before then the hand is still unknown.
        hand: list[str | None] = [None] * HAND_SIZE
        if len(recent) >= HAND_SIZE:
            in_hand = [c for c in cards if c not in recent]
            hand = (in_hand + [None] * HAND_SIZE)[:HAND_SIZE]

        # With the whole deck known the hand is exact; the card drawn next is
        # the one played four plays ago, because it is at the front of the
        # queue behind the hand.
        complete = known >= DECK_SIZE
        nxt = None
        if complete and len(plays) >= HAND_SIZE:
            candidate = str(plays[-HAND_SIZE].get("card") or "")
            if candidate and candidate in cards:
                nxt = candidate
        return Cycle(
            hand=hand,
            next=nxt,
            known=min(known, DECK_SIZE),
            unseen=unseen,
            elixir=round(self._elixir, 1),
            elixir_rate=round(
                (2.0 if t >= DOUBLE_ELIXIR_AT else 1.0) / SECONDS_PER_ELIXIR, 3
            ),
            history=list(self._history),
            complete=complete,
        ).__dict__

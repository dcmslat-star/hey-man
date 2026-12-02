"""Learn the deck from the hand, with no configuration.

Every frame the card reader gives up to five card identities: the next card
and the four in hand. Over a few plays the union of those identities is the
deck. Eight distinct cards means the deck is complete; from then on the
8-card cycle is deterministic and can be tracked properly.
"""
from __future__ import annotations

DECK_SIZE = 8


class DeckCapture:
    def __init__(self) -> None:
        self._order: list[str] = []
        self._seen: set[str] = set()

    def reset(self) -> None:
        self._order.clear()
        self._seen.clear()

    def seed(self, names) -> None:
        """Start from a deck learnt in an earlier match (persisted)."""
        self.reset()
        for name in names:
            if name and name not in self._seen and len(self._order) < DECK_SIZE:
                self._seen.add(name)
                self._order.append(name)

    def observe(self, names) -> bool:
        """Add new cards up to a full deck. Returns True on completion.

        Once eight are known, further names are ignored: a ninth would mean
        a misread, and the deck is already determined.
        """
        was_complete = self.complete
        for name in names:
            if self.complete:
                break
            if name and name not in self._seen:
                self._seen.add(name)
                self._order.append(name)
        return self.complete and not was_complete

    @property
    def deck(self) -> list[str]:
        """Cards seen so far, in first-seen order."""
        return list(self._order)

    @property
    def complete(self) -> bool:
        return len(self._order) >= DECK_SIZE

    @property
    def count(self) -> int:
        return len(self._order)

    def snapshot(self) -> dict:
        return {
            "cards": list(self._order),
            "count": len(self._order),
            "complete": self.complete,
        }

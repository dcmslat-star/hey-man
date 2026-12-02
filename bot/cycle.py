"""Deck cycle tracking: the 8-card queue and the next card."""
from __future__ import annotations

from collections import deque

from .cards import CardDB

DECK_SIZE = 8


class CycleTracker:
    def __init__(self, deck: list[str], db: CardDB) -> None:
        if len(deck) != DECK_SIZE:
            raise ValueError(f"deck needs {DECK_SIZE} cards, got {len(deck)}")
        for name in deck:
            if name not in db:
                raise KeyError(f"unknown card in deck: {name}")
        self._deck = list(deck)
        self.reset()

    def reset(self) -> None:
        self._queue = deque(self._deck[4:])
        self._hand = self._deck[:4]

    @property
    def hand(self) -> list[str]:
        return list(self._hand)

    @property
    def next_card(self) -> str:
        return self._queue[0]

    def play(self, name: str) -> None:
        if name not in self._hand:
            raise ValueError(f"{name} is not in hand")
        slot = self._hand.index(name)
        self._hand[slot] = self._queue.popleft()
        self._queue.append(name)

    def snapshot(self) -> dict:
        return {
            "hand": list(self._hand),
            "next": self.next_card,
            "queue": list(self._queue),
        }

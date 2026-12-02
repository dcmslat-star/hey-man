"""Card database."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Card:
    name: str
    cost: int
    type: str
    role: str
    target: str
    count: int = 1

    @property
    def is_spell(self) -> bool:
        return self.type == "spell"


class CardDB:
    def __init__(self, path: Path | str) -> None:
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        self._cards: dict[str, Card] = {
            name: Card(
                name=name,
                cost=meta["cost"],
                type=meta["type"],
                role=meta["role"],
                target=meta.get("target", "ground"),
                count=int(meta.get("count", 1)),
            )
            for name, meta in raw["cards"].items()
        }

    def __len__(self) -> int:
        return len(self._cards)

    def __contains__(self, name: object) -> bool:
        return name in self._cards

    def get(self, name: str) -> Card:
        try:
            return self._cards[name]
        except KeyError:
            raise KeyError(f"unknown card '{name}'") from None

    def as_dict(self, name: str) -> dict:
        return asdict(self.get(name))

    def names(self) -> list[str]:
        return sorted(self._cards)

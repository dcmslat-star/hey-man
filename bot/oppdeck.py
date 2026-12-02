"""Infer the opponent's deck from the units they drop, and track elixir.

Their cards are learnt the way a player learns them: a unit of theirs that
has been seen as the same unit for a while — in two separate plays, or on
one long, clear track — names the card that played it. A single noisy frame
never fills their deck, which is what used to invent cards such as a Lava
Hound they never played.

Their elixir is an account: both players start a match with 5, elixir
regenerates, and every card seen being played is paid for. Anything they
play that leaves no unit (a spell) can't be seen, so the estimate can read
high, never low, which is the safe direction for the bot. A card they could
not have afforded is treated as a misread and not paid for.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

DECK_SIZE = 8

SECONDS_PER_ELIXIR = 2.8
START_ELIXIR = 5.0
MAX_ELIXIR = 10.0
# The last minute of a three minute match is double elixir.
DOUBLE_ELIXIR_AT = 120.0
# Units a card spawns appear together; this groups one play's spawns.
SPAWN_WINDOW = 1.2


class UnitCatalog:
    def __init__(
        self, path: Path | str, summons_path: Path | str | None = None
    ) -> None:
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8"))
        raw = raw.get("units", raw)
        self._unit_to_cards: dict[str, list[str]] = {
            k: list(v) for k, v in raw.items()
        }
        self._card_to_units: dict[str, list[str]] = {}
        for unit, cards in self._unit_to_cards.items():
            for card in cards:
                self._card_to_units.setdefault(card, []).append(unit)
        # How many of each unit a card spawns: this is what tells a Barbarian
        # Barrel (one barbarian) from Barbarians (five) after the fact.
        self._summons: dict[str, dict[str, int]] = {}
        spath = Path(summons_path) if summons_path else path.with_name(
            "card_summons.json"
        )
        if spath.exists():
            try:
                body = json.loads(spath.read_text(encoding="utf-8"))
                self._summons = {
                    card: {u: int(c) for u, c in units.items()}
                    for card, units in body.get("cards", {}).items()
                }
            except (ValueError, OSError):
                self._summons = {}

    def summons_for(self, card: str) -> dict[str, int]:
        return self._summons.get(card, {})

    def __len__(self) -> int:
        return len(self._unit_to_cards)

    def cards_for(self, unit: str) -> list[str]:
        return self._unit_to_cards.get(unit, [])

    def units_for(self, card: str) -> list[str]:
        return self._card_to_units.get(card, [])

    def deck_units(self, deck: list[str]) -> set[str]:
        out: set[str] = set()
        for card in deck:
            out.update(self.units_for(card))
        return out


class OpponentDeck:
    """The opponent's cards seen so far this battle. Call ``reset`` between
    battles."""

    # A track counts once it's been detected this many times, or three times
    # over at least MIN_TRACK_AGE seconds (so it works at any frame rate).
    MIN_FRAMES = 5
    MIN_TRACK_AGE = 1.2
    # A track must be seen this many frames, or for MIN_TRACK_AGE, before it
    # is charged as a play, so a ghost that flickers for a frame never spends
    # elixir.
    PLAY_HITS = 3
    # A unit names a card once it's been seen in two plays: tracks that
    # started at least this far apart, in seconds. A card is replayed within
    # a cycle of the deck, while a unit misread as theirs for one track
    # would otherwise fill their deck with a card they don't have.
    REPLAY_GAP = 5.0
    # A single track also names a card without waiting for a second play
    # once it has been detected this many times over at least SURE_DURATION
    # seconds, with enemy side votes this many times ally votes. Useful for
    # buildings and heavy units that live long and aren't replayed quickly.
    # The capture runs at ~2.5 fps, so keep these low enough that a troop
    # which survives a few seconds is confirmed.
    SURE_FRAMES = 7
    SURE_DURATION = 2.5
    SURE_SIDE_RATIO = 3.0
    # How much an enemy unit from a card the opponent hasn't been seen to
    # play is rated, against one from a card they have (see favour).
    NEW_CARD_WEIGHT = 0.5
    # A play costing more than the elixir we believe they have, plus this
    # much slack, is a misread and is not paid for: the estimate can read
    # high, never low, so a real play always fits.
    COST_SLACK = 0.8
    # A card cannot be replayed until its own cycle comes round again (eight
    # plays). Allow a couple of plays of slack for detections that were
    # missed; anything closer than that is the same unit re-acquired by the
    # tracker, not a second play.
    CYCLE_SIZE = 8
    CYCLE_SLACK = 2

    def __init__(self, catalog: UnitCatalog, deck: list[str]) -> None:
        self._catalog = catalog
        self._deck = list(deck)
        self.reset()

    def reset(self) -> None:
        self.cards: list[str] = []
        self.unresolved: set[str] = set()
        self.plays: list[dict] = []
        # track id -> (unit, born, sure), in the order first counted.
        self._seen: dict[int, tuple[str, float, bool]] = {}
        self._possible: set[str] = set()
        self._complete = False
        # Elixir account.
        self._elixir = START_ELIXIR
        self._elapsed = 0.0
        self._clock = time.monotonic()
        self._paid: set[int] = set()
        self._groups: dict[int, dict] = {}
        self._counts: dict[str, int] = {}
        # card -> born times of every distinct play that looked like it,
        # whether or not the elixir account could pay for it.
        self._observed: dict[str, list[float]] = {}
        self._last_play: tuple[str, float] | None = None
        # How many plays have been recorded, and when each card was last
        # played. A card cannot come back before the cycle comes round again
        # (eight plays), so the same card inside that window is the same unit
        # re-acquired by the detector, not a new play.
        self._play_count = 0
        self._play_at: dict[str, int] = {}

    def set_deck(self, deck: list[str]) -> None:
        self._deck = list(deck)

    def apply_exact(
        self,
        deck: list[str] | None = None,
        elixir: float | None = None,
        plays: list[dict] | None = None,
    ) -> None:
        """Overwrite the inferred values with an exact read from memory.

        Called every frame after ``update`` so a vision miss cannot pull the
        tracker away from the real deck or elixir. The clock is reset to now,
        so the regenerate step continues from the exact value between polls.
        """
        if deck:
            unique = list(dict.fromkeys(c for c in deck if c))
            self.cards = unique[:DECK_SIZE]
            self._complete = len(self.cards) >= DECK_SIZE
        if plays is not None:
            self.plays = list(plays)[-16:]
        if elixir is not None:
            self._elixir = max(0.0, min(MAX_ELIXIR, float(elixir)))
            self._clock = time.monotonic()

    # -- elixir ---------------------------------------------------------

    def _regenerate(self) -> None:
        now = time.monotonic()
        dt = max(0.0, now - self._clock)
        self._clock = now
        self._elapsed += dt
        rate = 2.0 if self._elapsed >= DOUBLE_ELIXIR_AT else 1.0
        self._elixir = min(
            MAX_ELIXIR, self._elixir + dt * rate / SECONDS_PER_ELIXIR
        )

    def enemy_elixir(self) -> float:
        self._regenerate()
        return round(self._elixir, 1)

    def peek_elixir(self) -> float:
        """The estimate as of now, without advancing the account.

        Safe to call from the UI thread while the bot loop is running, so the
        Cycle tab can show a number that climbs between frames."""
        now = time.monotonic()
        dt = max(0.0, now - self._clock)
        rate = 2.0 if self._elapsed + dt >= DOUBLE_ELIXIR_AT else 1.0
        value = min(MAX_ELIXIR, self._elixir + dt * rate / SECONDS_PER_ELIXIR)
        return round(value, 1)

    def elixir_rate(self) -> float:
        """Elixir per second they are generating right now (1x or 2x)."""
        rate = 2.0 if self._elapsed >= DOUBLE_ELIXIR_AT else 1.0
        return round(rate / SECONDS_PER_ELIXIR, 3)

    def _charge(self, card: str) -> tuple[bool, float, float]:
        """Take the card's cost from the elixir account.

        They can't have spent what they never had. A card that doesn't fit
        the account is not paid for, so one misread cannot drag the estimate
        to zero; the play itself is still recorded by _observe_plays."""
        try:
            cost = float(_cost_estimate(card, self._catalog))
        except Exception:
            cost = 4.0
        self._regenerate()
        if cost > self._elixir + self.COST_SLACK:
            return False, self._elixir, self._elixir
        before = self._elixir
        self._elixir = max(0.0, before - cost)
        return True, before, self._elixir

    # -- learning -------------------------------------------------------

    def _enough(self, track) -> bool:
        """Seen often enough to count: the frame count, or three sightings
        spread over MIN_TRACK_AGE seconds at a lower frame rate."""
        return track.hits >= self.MIN_FRAMES or (
            track.hits >= 3
            and track.seen - track.born >= self.MIN_TRACK_AGE
        )

    def _play_enough(self, track) -> bool:
        return track.hits >= self.PLAY_HITS and (
            track.seen - track.born >= self.MIN_TRACK_AGE
        )

    def update(self, tracks) -> None:
        self._regenerate()
        self._observe_plays(tracks)
        changed = False
        for track in tracks:
            if getattr(track, "effective", track.side) != "enemy":
                if self._seen.pop(track.id, None) is not None:
                    changed = True
                continue
            if not self._enough(track):
                continue
            seen = (track.unit, track.born, self._is_sure(track))
            if self._seen.get(track.id) != seen:
                self._seen[track.id] = seen
                changed = True
        if changed:
            self._rebuild()

    def _is_sure(self, track) -> bool:
        """Whether one track alone is clear and long-lived enough to name
        its card without waiting for a second play."""
        return (
            track.hits >= self.SURE_FRAMES
            and track.seen - track.born >= self.SURE_DURATION
            and track.side_votes.get("enemy", 0.0)
            >= self.SURE_SIDE_RATIO * track.side_votes.get("ally", 0.0)
        )

    def _observe_plays(self, tracks) -> None:
        """One deduction per card played, grouping a card's spawns. This only
        spends elixir; the deck itself is learnt from confirmed sightings in
        _rebuild, so a single phantom track can never add a card."""
        now = time.monotonic()
        for track in tracks:
            if getattr(track, "effective", track.side) != "enemy" or not self._play_enough(track):
                continue
            if track.id in self._paid or track.unit == "unknown":
                continue
            if not self._catalog.cards_for(track.unit):
                continue
            self._paid.add(track.id)
            key = int(track.born / SPAWN_WINDOW)
            group = self._groups.setdefault(
                key, {"units": {}, "born": track.born, "x": 0.0, "y": 0.0, "n": 0}
            )
            group["units"][track.unit] = group["units"].get(track.unit, 0) + 1
            # Remember where the spawn was seen so the UI can keep a picture
            # of the card actually on the arena.
            group["x"] += float(getattr(track, "x", 0.0) or 0.0)
            group["y"] += float(getattr(track, "y", 0.0) or 0.0)
            group["n"] += 1
        ready = [
            key
            for key, group in self._groups.items()
            if now - group["born"] > SPAWN_WINDOW + 0.4
        ]
        for key in ready:
            group = self._groups.pop(key)
            card = self._card_for_units(group["units"])
            if card is None:
                continue
            x = group["x"] / group["n"] if group["n"] else 0.0
            y = group["y"] / group["n"] if group["n"] else 0.0
            # Remember distinct plays only when the units can only be one
            # card. An ambiguous unit (a Lava Hound could be the event Super
            # Lava Hound) never gets added this way, so a misread can't fill
            # their deck.
            certain = self._certain_card(group["units"])
            if certain is not None:
                times = self._observed.setdefault(certain, [])
                if not times or group["born"] - times[-1] > SPAWN_WINDOW:
                    times.append(group["born"])
            # The same card this soon after its last play is one unit the
            # tracker lost and found again, not a new play. Recording it twice
            # would corrupt both the cycle and the elixir account.
            last = self._play_at.get(card)
            if (
                last is not None
                and self._play_count - last < self.CYCLE_SIZE - self.CYCLE_SLACK
            ):
                continue
            self._play_count += 1
            self._play_at[card] = self._play_count
            try:
                cost = float(_cost_estimate(card, self._catalog))
            except Exception:
                cost = 4.0
            charged, before, after = self._charge(card)
            # Every real play gets a record, with a picture and the match
            # clock, whether or not the estimate could pay for it: the card
            # was still played.
            entry = {
                "card": card,
                "cost": cost,
                "charged": charged,
                "t": round(self._elapsed, 1),
                "x": round(x, 1),
                "y": round(y, 1),
                # Monotonic spawn time, used to fetch the right saved frame.
                "born": group["born"],
            }
            if charged:
                entry["before"] = round(before, 1)
                entry["after"] = round(after, 1)
                # A charged, affordable play is strong evidence: the card
                # joins their deck now instead of waiting for a replay.
                self._counts[card] = self._counts.get(card, 0) + 1
            self.plays.append(entry)
            self.plays = self.plays[-16:]
            self._last_play = (card, time.monotonic())
            if charged:
                self._rebuild()

    def _card_for_units(self, counts: dict[str, int]) -> str | None:
        """The card that made this group of units.

        A card is ranked by how many spawns it explains: too many observed
        units of a kind rules a card out (three barbarians cannot come from
        a one-barbarian barrel), and missing spawns only break ties, since a
        fast unit can slip past the detector. Cards already known to be in
        their deck win ties, then the cheapest.
        """
        sets = [set(self._catalog.cards_for(unit)) for unit in counts]
        sets = [s for s in sets if s]
        if not sets:
            return None
        candidates = set.intersection(*sets)
        if not candidates:
            candidates = set.union(*sets)

        def score(card: str) -> tuple[int, int, float]:
            expected = self._catalog.summons_for(card)
            surplus = sum(
                max(0, seen - expected.get(unit, 0))
                for unit, seen in counts.items()
            )
            missing = sum(
                want for unit, want in expected.items() if unit not in counts
            )
            return (surplus, missing, float(_cost_estimate(card, self._catalog)))

        known = [c for c in candidates if c in self.cards]
        pool = known or list(candidates)
        return min(pool, key=score)

    def _certain_card(self, counts: dict[str, int]) -> str | None:
        """The one card these units can be, or None when several fit."""
        sets = [set(self._catalog.cards_for(unit)) for unit in counts]
        sets = [s for s in sets if s]
        if not sets:
            return None
        candidates = set.intersection(*sets)
        if len(candidates) != 1:
            return None
        return next(iter(candidates))

    def _rebuild(self) -> None:
        """Work out their cards from what every track was seen as. A unit
        seen in two plays (REPLAY_GAP), or on one sure track, and made by
        one card names it; a card named by more tracks than another is kept
        first, should the units seen name more cards than a deck holds (some
        must be misnamed)."""
        counts = Counter(unit for unit, _, _ in self._seen.values())
        support: dict[str, int] = {}
        ambiguous: list[str] = []
        for unit in self._confirmed_units():
            cards = self._catalog.cards_for(unit)
            if len(cards) == 1:
                support[cards[0]] = support.get(cards[0], 0) + counts.get(unit, 0)
            elif cards:
                ambiguous.append(unit)
        cards = list(support)  # first seen first
        # A card we saw played and paid for is also evidence, counted even
        # when its unit stayed unresolved (e.g. an ambiguous troop).
        for card, n in self._counts.items():
            support[card] = support.get(card, 0) + n
            if card not in cards:
                cards.append(card)
        # Two separate plays of the same card also name it, even when the
        # elixir account was too low to charge the first one (early in a
        # match the estimate lags the real bar).
        for card, times in self._observed.items():
            if len(times) < 2:
                continue
            support[card] = support.get(card, 0) + len(times)
            if card not in cards:
                cards.append(card)
        if len(cards) > DECK_SIZE:
            kept = sorted(cards, key=lambda c: -support.get(c, 0))[:DECK_SIZE]
            cards = [c for c in cards if c in kept]
        self.cards = cards
        self.unresolved = {
            unit for unit in ambiguous if not self._made_by_known(unit)
        }
        self._complete = len(self.cards) + len(self._cover()) >= DECK_SIZE
        units: set[str] = set()
        for card in self.cards:
            units.update(self._catalog.units_for(card))
        units |= self.unresolved
        if self._complete:
            for unit in self.unresolved:
                for card in self._catalog.cards_for(unit):
                    units.update(self._catalog.units_for(card))
        self._possible = units

    def _confirmed_units(self) -> list[str]:
        """The units seen in two plays, or followed clearly on one long
        track, in the order they were first seen."""
        starts: dict[str, list[float]] = {}
        sure_units: set[str] = set()
        order: list[str] = []
        for unit, born, sure in self._seen.values():
            if unit not in starts:
                starts[unit] = []
                order.append(unit)
            if born is not None:
                starts[unit].append(born)
            if sure:
                sure_units.add(unit)
        return [
            unit
            for unit in order
            if unit in sure_units
            or (
                starts[unit]
                and max(starts[unit]) - min(starts[unit]) >= self.REPLAY_GAP
            )
        ]

    @property
    def complete(self) -> bool:
        return self._complete

    def possible_units(self) -> set[str]:
        """The units their known cards make, plus the unresolved ones. Once
        the deck is complete, any unit they can play is one of these."""
        return set(self._possible)

    def _made_by_known(self, unit: str) -> bool:
        return any(unit in self._catalog.units_for(card) for card in self.cards)

    def _cover(self) -> tuple[str, ...]:
        """The fewest cards that make every unresolved unit. Exact for the
        small sets this sees; cards are grouped by the unresolved units they
        make so the search stays tiny."""
        remaining = set(self.unresolved)
        if not remaining:
            return ()
        candidates = sorted(
            {c for u in remaining for c in self._catalog.cards_for(u)}
        )
        pool: list[tuple[frozenset[str], str]] = [
            (frozenset(self._catalog.units_for(c)) & remaining, c)
            for c in candidates
        ]
        forced: list[str] = []
        while remaining:
            by_cov: dict[frozenset[str], str] = {}
            for cov, card in pool:
                cov_rem = cov & remaining
                if cov_rem:
                    by_cov.setdefault(cov_rem, card)
            pool = [
                (cov, card)
                for cov, card in by_cov.items()
                if not any(cov < other for other in by_cov)
            ]
            picked = False
            for unit in list(remaining):
                covering = [(cov, card) for cov, card in pool if unit in cov]
                if len(covering) == 1:
                    cov, card = covering[0]
                    forced.append(card)
                    remaining -= cov
                    picked = True
                    break
            if not picked:
                break
        if not remaining:
            return tuple(forced)
        for size in range(1, len(remaining) + 1):
            for cover in combinations(pool, size):
                made = set().union(*(cov for cov, _ in cover))
                if remaining <= made:
                    return (*forced, *(card for _, card in cover))
        return tuple(forced)

    def favour(self) -> tuple[set[str], float]:
        """How to name the opponent's units: (favoured, others) for the unit
        model. Their known cards' units are favoured, and the rest rated at
        NEW_CARD_WEIGHT, or not at all once their deck is complete. Knowing
        nothing, nothing is."""
        possible = self.possible_units()
        if not possible:
            return set(), 1.0
        return possible, 0.0 if self._complete else self.NEW_CARD_WEIGHT


_CARD_DB = None


def _cost_estimate(card: str, catalog: UnitCatalog) -> int:
    from .cards import CardDB
    from .paths import resource

    global _CARD_DB
    if _CARD_DB is None:
        _CARD_DB = CardDB(resource("data", "cards.json"))
    try:
        return _CARD_DB.get(card).cost
    except Exception:
        return 4

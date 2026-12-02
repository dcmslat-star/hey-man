"""Wire the models into one GameState per frame. No policy here."""
from __future__ import annotations

import json
import time

import cv2
import numpy as np
from .assign import linear_sum_assignment
from .cards import CardDB
from .cycle import CycleTracker
from .deck_capture import DeckCapture
from .elixir import ElixirEstimator, bar_shows, elixir_from_fill, pink_columns
from .gamestate import GameState, HandCard
from .models import CardEmbedder, DigitModel, UnitTiles
from .memory import MemoryReader
from .oppdeck import OpponentDeck, UnitCatalog
from .paths import resource, writable_dir
from .screen_consts import (
    CARD_BOXES,
    ELIXIR_BOX,
    ELIXIR_NUMBER_BOX,
    HAND_TAP_POINTS,
    TOWER_BOXES,
    TOWER_AUTO_REGIONS,
    TOWER_LAYOUTS,
    TOWER_TILES,
    UNIT_VIEW_BOX,
    crop_box,
    to_canonical,
    unit_view,
)
from .towers import TowerHPReader
from .tracker import Detection, UnitTracker
from .units_catalog import (
    CAN_LAND_ON_TOWERS,
    DETECTOR_UNITS,
    FLYERS,
    JUMPS_RIVER,
    SMALL_UNITS,
)
from .vision import Screen

HAND_SIZE = 5
MEMORY_BONUS = 0.10
DECK_SIZE = 8
# The game draws an unaffordable card with no colour at all: every pixel's
# red, green and blue are equal. An affordable (playable) card keeps its art's
# colour. That makes "coloured" a far more reliable affordability test than
# the elixir bar, and only coloured cards are ever tapped.
CARD_COLOUR_STD = 5.0
# A coloured card that still reads below this is ambiguous, so it is shown but
# not played. The margin is the gap to the next-best different card: a card
# that is only slightly ahead is a guess and is not played either.
CARD_PLAY_CONF = 0.62
CARD_PLAY_MARGIN = 0.10
# Where the deck learnt in an earlier match is remembered between launches.
DECK_FILE = "deck.json"


def card_is_coloured(card: np.ndarray) -> bool:
    """Whether a card face is drawn in colour (affordable) rather than grey."""
    height, width = card.shape[:2]
    if height < 8 or width < 8:
        return False
    art = card[
        int(0.10 * height):int(0.70 * height),
        int(0.20 * width):int(0.80 * width),
    ].astype(np.float32)
    if art.size == 0:
        return False
    return float(np.mean(np.std(art, axis=2))) > CARD_COLOUR_STD

# A hand card joins the captured deck when it reads clearly: either a high
# cosine with a clear margin over the next-best card, or a slightly lower
# cosine with a wide margin (some card arts consistently read lower but are
# still unmistakable).
DECK_CONF_MIN = 0.75
DECK_MARGIN_MIN = 0.02
DECK_RELAX_CONF = 0.60
DECK_RELAX_MARGIN = 0.08
# A card must survive three consecutive frames before it joins the deck
# (about a second now that capture is faster), so a one- or two-frame
# confusion — Fireball read as Poison, Ram Rider as Royal Recruits — can't
# lock a wrong card in.
DECK_CONFIRM = 3
DECK_STALE = 3
# Three frames running with a confident card outside a full deck means the
# player changed decks. One noisy frame never resets it.
FOREIGN_RESET = 3
# The unrestricted matcher must be this sure before its card counts as
# evidence that the saved deck is stale.
FOREIGN_CONF = 0.80
# Weakly-read tiny troops are only reported when they move: phantom firings
# from arena artwork stay put, while a real spirit or skeleton walks off its
# spawn tile within a frame or two.
SMALL_CRED_CONF = 0.35
SMALL_CRED_MOVE = 0.45


class CardDetector:
    """Next card + four in hand, by global assignment over the known cards.

    While the deck is unknown every card in the database is a candidate. Once
    the eight cards are known the assignment is restricted to them, which is
    what makes a greyed (unaffordable) card readable: eight candidates with a
    cost badge is a much easier problem than a hundred.
    """

    def __init__(
        self,
        card_names: list[str],
        embedder: CardEmbedder,
        deck: list[str] | None = None,
    ) -> None:
        self._all_names = list(card_names)
        self._embedder = embedder
        self._index = embedder.art_index()
        # The card database and the embedding library disagree on a few
        # spellings (mini_pekka vs minipekka), so match loosely on the name
        # with separators removed before giving up.
        self._loose: dict[str, str] = {}
        for key in self._index:
            self._loose.setdefault(key.replace("_", ""), key)
        self._deck: list[str] | None = None
        self._columns: list[str | None] = []
        self._vectors = np.empty((0, 128), dtype=np.float32)
        self._owners = np.empty(0, dtype=np.int64)
        self._last: list[str | None] | None = None
        self._threshold = 0.45
        # Cosine similarity of each position to the card it was read as, so
        # callers can tell a confident read from a guess.
        self.confidence: list[float] = []
        # How much better the chosen card is than the next different card.
        self.margin: list[float] = []
        # Best match per position with *no* deck restriction. This is what
        # detects that the player has switched decks: a restricted matcher
        # can never report a card outside the learnt eight.
        self.unfiltered: list[tuple[str, float]] = []
        self.set_deck(deck)

    def _art_name(self, name: str) -> str:
        if name in self._index:
            return name
        return self._loose.get(name.replace("_", ""), name)

    def set_deck(self, deck: list[str] | None) -> None:
        """Restrict matching to the eight learnt cards (or every card)."""
        names = list(self._all_names)
        if deck and len(deck) == DECK_SIZE:
            known = [name for name in deck if self._art_name(name) in self._index]
            if len(known) == DECK_SIZE:
                names = known
                self._deck = list(known)
            else:
                self._deck = None
        else:
            self._deck = None
        self._columns = [*names, *([None] * HAND_SIZE)]
        arts, owners = [], []
        for i, name in enumerate(self._columns):
            art = "blank" if name is None else self._art_name(name)
            if art not in self._index:
                raise KeyError(f"no art embedding for '{name}'")
            variants = [art, f"{art}_ev1"]
            if name is not None:
                # Captured in-game renders of the same card, if any.
                variants += [
                    key for key in self._index
                    if key.startswith(f"{art}__ingame")
                ]
            for variant in variants:
                if variant in self._index:
                    arts.append(self._embedder.vectors[self._index[variant]])
                    owners.append(i)
        self._vectors = np.stack(arts)
        self._owners = np.array(owners)
        self._last = None

    @property
    def deck(self) -> list[str]:
        return list(self._deck) if self._deck else []

    def reset(self) -> None:
        self._last = None

    def set_threshold(self, threshold: float) -> None:
        self._threshold = threshold

    def read(self, shot: np.ndarray) -> list[tuple[int, str | None, int]]:
        crops = [c for c in (crop_box(shot, b) for b in CARD_BOXES) if c.size]
        if not crops:
            return []
        emb = self._embedder.embed(crops)
        all_cost = 1.0 - emb @ self._embedder.vectors.T
        self.unfiltered = []
        for i, j in enumerate(np.argmin(all_cost, axis=1)):
            art = self._embedder.names[int(j)]
            if art == "blank":
                continue
            # In-game reference vectors are named "<art>__ingame<N>".
            self.unfiltered.append((art.split("__")[0], 1.0 - float(all_cost[i, j])))
        art_cost = 1.0 - emb @ self._vectors.T
        costs = np.full((len(crops), len(self._columns)), np.inf)
        for art in range(self._vectors.shape[0]):
            owner = self._owners[art]
            costs[:, owner] = np.minimum(costs[:, owner], art_cost[:, art])
        if self._last is not None:
            # A hand position keeps either the card it held last frame or
            # the card that was next: after a play the hand shifts, so the
            # next card moves into a slot and should win the close calls.
            for i in range(min(len(crops), len(self._last))):
                kept = {self._last[i]}
                if i >= 1:
                    kept.add(self._last[0])
                for prev in kept:
                    if prev is None:
                        continue
                    try:
                        column = self._columns.index(prev)
                    except ValueError:
                        continue
                    costs[i, column] = max(0.0, costs[i, column] - MEMORY_BONUS)
        rows, cols = linear_sum_assignment(costs)
        names: list[str | None] = [None] * len(crops)
        self.confidence = [0.0] * len(crops)
        self.margin = [0.0] * len(crops)
        for i, j in zip(rows, cols):
            column = self._columns[j]
            if column is not None:
                # Best cost for a different card, for the confidence margin.
                other = np.inf
                for k, name in enumerate(self._columns):
                    if name is not None and name != column:
                        other = min(other, float(costs[i, k]))
                if np.isfinite(other):
                    self.margin[i] = other - float(costs[i, j])
            # Always show the best match: an unaffordable (greyed) card still
            # has an art, and blanking the slot loses information. Whether
            # the read is trusted is kept separately, and only trusted reads
            # are ever played (see GameState.affordable).
            names[i] = self._columns[j]
            self.confidence[i] = 1.0 - float(costs[i, j])
        self._last = names
        out: list[tuple[int, str | None, int]] = []
        for i, name in enumerate(names):
            centre = HAND_TAP_POINTS[i - 1] if i >= 1 else (0, 0)
            out.append((i, name, centre))
        return out


class LiveReader:
    def __init__(self, cfg: dict) -> None:
        self._cfg = cfg
        models = resource(cfg.get("models_dir", "models"))
        self.db = CardDB(resource(cfg.get("card_db", "data/cards.json")))
        self.catalog = UnitCatalog(resource(cfg.get("units_db", "data/units.json")))

        self.screen = Screen(cfg.get("adb"), cfg.get("device"))
        self.memory: MemoryReader | None = None
        mem_cfg = cfg.get("memory") or {}
        if mem_cfg.get("enabled", True):
            try:
                # Read-only native memory is the exact source for the opponent
                # deck and live elixir; pixel vision stays the fallback. The
                # built-in debugger records what was proven while you play.
                self.memory = MemoryReader(
                    self.screen.adb,
                    self.screen.device,
                    debug=bool(mem_cfg.get("debug", True)),
                    debug_dir=mem_cfg.get("debug_dir"),
                )
            except (OSError, RuntimeError, ValueError):
                self.memory = None
        self._deck_path = writable_dir() / DECK_FILE
        saved_deck = self._load_deck()
        self.deck_capture = DeckCapture()
        if saved_deck:
            self.deck_capture.seed(saved_deck)
        self.cycle: CycleTracker | None = (
            CycleTracker(saved_deck, self.db) if saved_deck else None
        )

        digits_elixir = DigitModel(models / "elixir_digits.onnx", min_confidence=0.60)
        digits_tower = DigitModel(models / "tower_hp_digits.onnx")
        embedder = CardEmbedder(models / "card_embedder.onnx", models / "card_embeddings.npz")

        self._digits_elixir = digits_elixir
        self.cards = CardDetector(self.db.names(), embedder, deck=saved_deck)
        self.towers = TowerHPReader(
            digits_tower, TOWER_LAYOUTS, TOWER_AUTO_REGIONS
        )
        view_hw = (UNIT_VIEW_BOX[3] - UNIT_VIEW_BOX[1], UNIT_VIEW_BOX[2] - UNIT_VIEW_BOX[0])
        self.units = UnitTiles(models / "units_tiles.onnx", DETECTOR_UNITS, FLYERS, view_hw)

        self.tracker = UnitTracker()
        self.oppdeck = OpponentDeck(self.catalog, saved_deck or [])
        self.elixir = ElixirEstimator()

        self._deck_units: set[str] | None = (
            self.catalog.deck_units(saved_deck) if saved_deck else None
        )
        self._last_hand: dict[int, str | None] = {}
        self._votes: dict[str, int] = {}
        self._foreign_last: set[str] = set()
        self._foreign_hits = 0
        self._in_battle = False
        self._misses = 0
        self._miss_since: float | None = None
        self._hits = 0
        self._t0 = time.monotonic()
        self._battle_t0 = 0.0
        self._save_frames = False
        self._frame_dir = writable_dir() / "frames"
        self._frame_count = 0
        self.last_shot: np.ndarray | None = None
        self.apply_settings(cfg)

    def apply_settings(self, settings: dict) -> None:
        """Live knobs from the settings panel (no restart needed)."""
        self._settings = settings
        vision = settings.get("vision", {})
        self.units.OFFSET_CONF = float(vision.get("unit_threshold", 0.30))
        self.units.SMALL_CONF = float(vision.get("small_threshold", 0.12))
        self.units.MERGE_RADIUS = float(vision.get("merge_radius", 0.60))
        self.cards.set_threshold(float(vision.get("card_threshold", 0.45)))
        self._save_frames = bool(vision.get("save_frames", False))

    def _save_frame(self, shot: np.ndarray) -> None:
        self._frame_dir.mkdir(parents=True, exist_ok=True)
        self._frame_count += 1
        cv2.imwrite(str(self._frame_dir / f"frame_{self._frame_count:05d}.png"), shot)

    def _load_deck(self) -> list[str]:
        """The eight cards learnt in an earlier match, if still valid."""
        try:
            body = json.loads(self._deck_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        cards = body.get("cards") if isinstance(body, dict) else None
        if not isinstance(cards, list):
            return []
        out = [str(name) for name in cards]
        if (
            len(out) == DECK_SIZE
            and len(set(out)) == DECK_SIZE
            and all(name in self.db for name in out)
        ):
            return out
        return []

    def _save_deck(self, deck: list[str]) -> None:
        try:
            self._deck_path.write_text(
                json.dumps({"cards": list(deck)}, indent=2),
                encoding="utf-8",
            )
        except OSError:
            pass

    def _set_deck(self, deck: list[str]) -> None:
        """Use the learnt deck for card matching, the cycle and our units."""
        deck = list(deck)[:DECK_SIZE]
        if len(deck) != DECK_SIZE:
            return
        self.deck_capture.seed(deck)
        self.cards.set_deck(deck)
        self.cycle = CycleTracker(deck, self.db)
        self._deck_units = self.catalog.deck_units(deck)
        self.oppdeck.set_deck(deck)
        self._save_deck(deck)

    def tick(self) -> GameState:
        raw = self.screen.capture()
        shot = to_canonical(raw)
        self.last_shot = shot
        now = time.monotonic()

        if self._save_frames:
            self._save_frame(shot)

        number = self._digits_elixir.read(crop_box(shot, ELIXIR_NUMBER_BOX))
        bar = bar_shows(crop_box(shot, ELIXIR_BOX))
        # Read the hand every frame, and whether each card is drawn in colour
        # (affordable) or grey. A greyed card is never played, and this is a
        # much more reliable affordability signal than the elixir estimate.
        hand = self.cards.read(shot)
        crops = [crop_box(shot, box) for box in CARD_BOXES]
        coloured = [card_is_coloured(crop) for crop in crops]
        trusted_now = self._trusted(hand)
        elixir_visible = bar or number is not None
        # The elixir bar is the battle signal. The old check also required
        # three trusted hand reads, but greyed cards (most of a hand most of
        # the time) often fail the confidence test, so the bot kept deciding
        # it was not in a match and never looked at the enemy.
        #
        # One frame is not proof, though: a menu sliding over the elixir area
        # can make a digit reader blink once, and that single frame used to
        # count as a battle starting (and, on the way out, as a battle ending,
        # which made the auto-queue press Battle with no match behind it).
        # Two frames in a row is a real arena.
        self._hits = self._hits + 1 if elixir_visible else 0
        battle_like = self._hits >= 2

        if elixir_visible:
            self._miss_since = None
        elif self._miss_since is None:
            self._miss_since = now

        if not battle_like:
            self._misses += 1
            # A match only ends once the bar has been gone for a couple of
            # seconds: a big overlay over it, or a slow capture, can hide it
            # for a frame or two, and flipping in_battle mid-match used to
            # arm the auto-queue and report a phantom "next match started".
            gone_for = now - self._miss_since if self._miss_since else 0.0
            if gone_for >= 2.0 and self._in_battle:
                self._in_battle = False
                # The match is over. Forget the opponent's deck and elixir so
                # the result screen shows nothing and the next match starts
                # from a clean slate. A deck already learnt is kept until the
                # hand shows a different one.
                self.oppdeck.reset()
                self._votes.clear()
                self._foreign_last = set()
                self._foreign_hits = 0
                self.tracker.reset()
                # The match is over: show zeroed towers instead of leaving
                # the last match's health on screen in the lobby.
                self.towers.clear()
                if self.memory is not None:
                    self.memory.stop_units()
            # Never read units or play cards outside a battle: result screens
            # reuse arena art and the model would invent units from it. A
            # match that is still in progress keeps saying so while the bar
            # is hidden, so the queue does not arm halfway through.
            return GameState(
                t=now - self._t0, elixir=0, in_battle=self._in_battle,
                tower_hp=self.towers.latest(),
                reason=(
                    "not in a match (no hand or elixir bar)"
                    if not self._in_battle
                    else "elixir bar hidden this frame"
                ),
            )

        self._misses = 0
        if not self._in_battle:
            self._start_battle()
            self._in_battle = True
            hand = self.cards.read(shot)
            crops = [crop_box(shot, box) for box in CARD_BOXES]
            coloured = [card_is_coloured(crop) for crop in crops]
            trusted_now = self._trusted(hand)

        elixir = self._read_elixir(shot, now, number)
        self._observe_deck(hand, trusted_now)
        hp = self.towers.run(shot, now)

        view = unit_view(shot)
        probs, offsets = self.units.raw(view)
        probs = self.units.name_allies(probs, self._deck_units)
        # Enemy presence matters more than their exact card: rate unknown
        # units as strongly as known ones, so a new card is never hidden
        # while their deck is still being learnt.
        possible, _ = self.oppdeck.favour()
        probs = self.units.name_enemies(probs, possible, 1.0)
        found = self.units.decode(probs, offsets, self._blocked_mask(hp))

        dets: list[Detection] = []
        for side, channel, row, col, tile_x, tile_y in found:
            unit_index = channel // 2
            unit = self.units.known_units[unit_index]
            dets.append(
                Detection(
                    side="enemy" if side else "ally",
                    x=float(tile_x),
                    y=float(tile_y),
                    unit=unit,
                    conf=float(probs[channel, row, col]),
                )
            )

        # Exact unit boxes from memory. Vision stays the fallback: when the
        # memory sweep has units, its boxes replace any vision box that lands
        # on the same spot (memory knows the true owner and HP), and everything
        # else is left alone.
        mem_units: list[dict] = []
        if self.memory is not None and self._in_battle:
            try:
                mem_units = self.memory.poll_units()
            except Exception:  # noqa: BLE001 - memory must never stop a frame
                mem_units = []
        if mem_units:
            def _covered(det: Detection) -> bool:
                return any(
                    abs(det.x - float(u["x"])) <= 1.2
                    and abs(det.y - float(u["y"])) <= 1.2
                    for u in mem_units
                )

            dets = [d for d in dets if not _covered(d)]
            for u in mem_units:
                # Never reuse ``hp`` here: it holds the tower-HP dict for this
                # frame. Shadowing it with a unit's integer HP made every later
                # tick raise "'int' object is not iterable", which froze the
                # reader and stopped the bot as soon as the first unit spawned.
                unit_hp = u.get("hp")
                hmax = u.get("hp_max") or 0
                dets.append(
                    Detection(
                        side="ally" if int(u.get("team") or 0) == 1 else "enemy",
                        x=float(u["x"]),
                        y=float(u["y"]),
                        unit=str(u.get("unit") or u.get("card_name") or "unknown"),
                        conf=1.0,
                        hp_frac=(
                            max(0.0, min(1.0, float(unit_hp) / float(hmax)))
                            if unit_hp is not None and hmax
                            else 1.0
                        ),
                        hp_known=bool(u.get("hp_known")),
                        exact=True,
                    )
                )
        allies, enemies = self.tracker.update(dets, now, self._deck_units)
        allies = [t for t in allies if self._credible(t)]
        enemies = [t for t in enemies if self._credible(t)]
        self.oppdeck.update([t for t in self.tracker.tracks if self._credible(t)])
        self._sync_cycle(hand)

        hand_cards = [
            HandCard(
                slot=i - 1,
                name=name,
                center=centre,
                cost=self.db.get(name).cost if name else 99,
                confident=(
                    name is not None
                    and coloured[i]
                    and self.cards.confidence[i] >= CARD_PLAY_CONF
                    and self.cards.margin[i] >= CARD_PLAY_MARGIN
                ),
            )
            for i, name, centre in hand
            if i >= 1
        ]
        next_name = hand[0][1] if hand else None

        # Exact overlay from live memory. Only applied when the reader has
        # validated structs; otherwise the vision estimate above is used.
        mem: dict = {}
        if self.memory is not None and self._in_battle:
            try:
                mem = self.memory.poll()
            except Exception:  # noqa: BLE001 - memory must never stop a frame
                mem = {}
        if mem:
            # If the two kings could not be told apart this frame, the "enemy"
            # fields may belong to our own king. Applying them would put our
            # own revealed cards into the opponent's list, which is the exact
            # mix-up we must never make. Wait for a confident frame instead.
            confident = bool(mem.get("local_confident", True))
            enemy_deck = mem.get("enemy_deck") or []
            enemy_plays = mem.get("enemy_plays")
            exact_elixir = mem.get("enemy_elixir")
            if confident and (enemy_deck or exact_elixir is not None
                              or enemy_plays):
                self.oppdeck.apply_exact(
                    deck=enemy_deck or None,
                    elixir=exact_elixir,
                    plays=enemy_plays,
                )

        # Exact tower health from the same memory sweep. The digit reader is
        # still the fallback (and the only source when memory is unavailable),
        # but when a tower character is present its HP is authoritative.
        if self.memory is not None and self._in_battle:
            try:
                mem_towers = self.memory.poll_towers()
            except Exception:  # noqa: BLE001 - memory must never stop a frame
                mem_towers = []
            if mem_towers:
                hp = dict(hp) if isinstance(hp, dict) else {}
                for tower in mem_towers:
                    name = tower.get("name")
                    value = tower.get("hp")
                    if name in TOWER_TILES and value is not None:
                        hp[name] = float(value)

        return GameState(
            t=now - self._t0,
            elixir=elixir,
            hand=hand_cards,
            next_card=next_name,
            allies=allies,
            enemies=enemies,
            tower_hp=hp,
            enemy_elixir=self.oppdeck.enemy_elixir(),
            opponent_cards=list(self.oppdeck.cards),
            opponent_plays=list(self.oppdeck.plays[-8:]),
            deck=list(self.deck_capture.deck),
            deck_complete=self.deck_capture.complete,
            match_t=now - self._battle_t0,
        )

    def _slot_trusted(self, index: int) -> bool:
        """Whether one position read clearly enough to play or learn from."""
        confidence = self.cards.confidence
        margin = self.cards.margin
        if index >= len(confidence) or index >= len(margin):
            return False
        strong = (
            confidence[index] >= DECK_CONF_MIN
            and margin[index] >= DECK_MARGIN_MIN
        )
        clear = (
            confidence[index] >= DECK_RELAX_CONF
            and margin[index] >= DECK_RELAX_MARGIN
        )
        return strong or clear

    def _trusted(self, hand: list[tuple[int, str | None, int]]) -> list[str]:
        """Cards read strongly enough to build the deck from. A strong read
        (high cosine *and* a clear margin over the next-best card) is reliable
        whether the card is coloured or greyed, so both vote. Weak greyed
        guesses don't: every hand slot usually holds a greyed card, and a
        guess there would invent a card."""
        out: list[str] = []
        confidence = self.cards.confidence
        margin = self.cards.margin
        for index, name, _ in hand:
            if index < 1 or name is None:
                continue
            if index >= len(confidence) or index >= len(margin):
                continue
            if (
                confidence[index] >= DECK_CONF_MIN
                and margin[index] >= DECK_MARGIN_MIN
            ):
                out.append(name)
        return out

    def reset_deck(self) -> None:
        """Forget the captured deck so it is recaptured from the hand."""
        self.deck_capture.reset()
        self.cards.set_deck(None)
        self.cycle = None
        self._deck_units = None
        self._last_hand = {}
        self._votes.clear()
        self._foreign_last = set()
        self._foreign_hits = 0
        self.oppdeck.set_deck([])
        try:
            self._deck_path.unlink(missing_ok=True)
        except OSError:
            pass

    def _start_battle(self) -> None:
        """Fresh readings for a new match, but keep a deck already known
        from an earlier match: it is recaptured as soon as the hand shows a
        card the old deck didn't have."""
        self.cards.reset()
        self.towers.reset()
        self.tracker.reset()
        self.oppdeck.reset()
        self.elixir.reset()
        if self.memory is not None:
            self.memory.reset_match()
            self.memory.start_units()
        self._battle_t0 = time.monotonic()
        self._last_hand = {}
        if self.cycle is not None:
            self.cycle.reset()

    def _observe_deck(
        self,
        hand: list[tuple[int, str | None, int]],
        trusted: list[str],
    ) -> None:
        """Learn the deck only from cards that read strongly frame after
        frame. Votes fade, so a card that stops appearing can't hold a slot
        forever, and a full deck is only thrown away when different cards
        keep showing up."""
        # Decay votes for anything not seen this frame.
        for name in list(self._votes):
            if name in trusted:
                continue
            self._votes[name] -= 1
            if self._votes[name] <= 0:
                del self._votes[name]
        for name in trusted:
            self._votes[name] = self._votes.get(name, 0) + 1

        if self.deck_capture.complete:
            known_art = {
                self.cards._art_name(name) for name in self.deck_capture.deck
            }
            # Read the hand without the deck restriction: a restricted match
            # can never name a card outside the learnt eight, so it could not
            # notice a deck switch.
            foreign = {
                art
                for art, conf in self.cards.unfiltered
                if conf >= FOREIGN_CONF and art not in known_art
            }
            if foreign:
                self._foreign_last = set(foreign)
                self._foreign_hits += 1
            else:
                self._foreign_last = set()
                self._foreign_hits = 0
            # Several frames running with a confident card outside the deck
            # means the player switched decks. A single noisy frame never
            # resets it.
            if self._foreign_hits >= FOREIGN_RESET:
                self.reset_deck()
                self._votes.clear()
                return

        stable = [name for name in trusted if self._votes.get(name, 0) >= DECK_CONFIRM]
        completed = self.deck_capture.observe(stable)
        if self.deck_capture.complete and (self.cycle is None or completed):
            self._set_deck(self.deck_capture.deck)

    def _read_elixir(self, shot: np.ndarray, now: float, number: int | None = None) -> int:
        if number is None:
            number = self._digits_elixir.read(crop_box(shot, ELIXIR_NUMBER_BOX))
        if number is not None and 0 <= number <= 10:
            return self.elixir.accept(number, now)
        measured = elixir_from_fill(pink_columns(crop_box(shot, ELIXIR_BOX)))
        return self.elixir.accept(int(round(measured)), now)

    def _blocked_mask(self, hp: dict[str, float]) -> np.ndarray:
        sub = self.units.sub
        rows, cols = self.units.cell_rows, self.units.cell_cols
        mask = np.zeros((self.units.channels, rows, cols), dtype=bool)
        for name, (tx0, ty0, tx1, ty1) in TOWER_TILES.items():
            if hp.get(name, -1) == 0:
                continue
            row_lo = max(0, rows - (ty1 + 1) * sub)
            row_hi = min(rows, rows - ty0 * sub)
            col_lo = max(0, tx0 * sub)
            col_hi = min(cols, (tx1 + 1) * sub)
            for index, unit in enumerate(self.units.known_units):
                if unit in FLYERS or unit in CAN_LAND_ON_TOWERS:
                    continue
                mask[index * 2, row_lo:row_hi, col_lo:col_hi] = True
                mask[index * 2 + 1, row_lo:row_hi, col_lo:col_hi] = True
        # The river, off the two bridges: ground units and buildings can't
        # stand on the water (only the units that jump it can). Masking it
        # stops the model inventing troops on the river's artwork.
        river_rows = (15, 16)
        bridges = frozenset({2, 3, 4, 13, 14, 15})
        for index, unit in enumerate(self.units.known_units):
            if unit in FLYERS or unit in CAN_LAND_ON_TOWERS:
                continue
            if unit in JUMPS_RIVER:
                continue
            for ty in river_rows:
                row_lo = max(0, rows - (ty + 1) * sub)
                row_hi = min(rows, rows - ty * sub)
                for tx in range(self.units.COLS):
                    if tx in bridges:
                        continue
                    col_lo, col_hi = tx * sub, min(cols, (tx + 1) * sub)
                    mask[index * 2, row_lo:row_hi, col_lo:col_hi] = True
                    mask[index * 2 + 1, row_lo:row_hi, col_lo:col_hi] = True
        return mask

    @staticmethod
    def _credible(track) -> bool:
        """Drop weak small-unit readings that never move off their spawn.

        Real spirits and skeletons walk/jump away; the model's phantom
        firings on arena art stay at the same spot for the whole match.
        """
        if track.unit not in SMALL_UNITS or track.conf >= SMALL_CRED_CONF:
            return True
        moved = float(np.hypot(track.x - track.sx, track.y - track.sy))
        return moved >= SMALL_CRED_MOVE

    def _sync_cycle(self, hand: list[tuple[int, str | None, int]]) -> None:
        if self.cycle is None:
            return
        current = {i: name for i, name, _ in hand if i >= 1}
        for slot, name in current.items():
            prev = self._last_hand.get(slot)
            if prev and name and prev != name:
                try:
                    self.cycle.play(prev)
                except ValueError:
                    pass
        self._last_hand = current

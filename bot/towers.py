"""Tower HP with the confirm / recover / rubble state machine."""
from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

UNKNOWN_HP = -1.0
RUBBLE_SECONDS = 6.0
BAR_SHARE = 0.03
BIG_DROP = 1000
CONFIRM_SECONDS = 0.3
RECOVER_SECONDS = 1.0

# Full HP of a princess and a king tower by level (the game's own tables).
# A princess reading that exactly matches one names the side's level, which
# gives the untouched king's HP even before its number is drawn.
FULL_HP = {
    "princess": (1400, 1512, 1624, 1750, 1890, 2030, 2184,
                 2352, 2534, 2786, 3052, 3346, 3668, 4032),
    "king": (2400, 2568, 2736, 2904, 3096, 3312, 3528,
             3768, 4008, 4392, 4824, 5304, 5832, 6408),
}


def _level_at_full(value: float) -> int | None:
    try:
        return FULL_HP["princess"].index(int(value)) + 1
    except ValueError:
        return None


def _measurable(box) -> bool:
    """False for placeholder boxes a layout cannot see (e.g. ally towers
    hidden under the HUD in the zoomed camera)."""
    x0, y0, x1, y1 = box
    return (x1 - x0) >= 8 and (y1 - y0) >= 6


def bar_share(crop: np.ndarray, enemy: bool) -> float:
    if crop.size == 0:
        return 0.0
    r, g, b = (crop[..., i].astype(np.int16) for i in range(3))
    if enemy:
        mask = (r > 170) & (g < 110) & (b > 60) & (b < 170) & (r - b > 60)
    else:
        mask = (b > 190) & (r < 130) & (g > 110) & (b - r > 90)
    return float(mask.mean())


def _text_lines(crop: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Find runs of white digit glyphs and group them into text lines.

    The HP number is white with a dark outline, so a brightness mask plus a
    horizontal close gives one component per glyph (or per digit pair). The
    glyphs of one number share a baseline; they are merged into a line here,
    which lets the reader find the number wherever the camera puts it.
    """
    if crop.size == 0:
        return []
    # White text on a bright bar: the digits glow pink on the enemy bar and
    # blue on ours, so hue/saturation change with the arena. What stays true
    # is that every channel of a glyph is bright, while the bar's colour is
    # deep in at least one channel. Requiring all three channels to be bright
    # keeps the digits and drops the coloured bar.
    mask = (
        (crop[..., 0] > 150) & (crop[..., 1] > 150) & (crop[..., 2] > 150)
    ).astype(np.uint8) * 255
    if not mask.any():
        return []
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((2, 3), np.uint8))
    total, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    glyphs: list[list[int]] = []
    for i in range(1, total):
        x, y, w, h, area = (int(v) for v in stats[i])
        # Glyph-sized pieces only: the tower bar and UI frames are far
        # larger, tiny specks are arena noise.
        if area < 12 or h < 5 or h > 28 or w < 3 or w > 100:
            continue
        glyphs.append([x, y, w, h])
    glyphs.sort(key=lambda g: g[0])

    lines: list[tuple[int, int, int, int]] = []
    used = [False] * len(glyphs)
    for i, glyph in enumerate(glyphs):
        if used[i]:
            continue
        x0, y0, w, h = glyph
        x1, y1 = x0 + w, y0 + h
        used[i] = True
        changed = True
        while changed:
            changed = False
            centre = (y0 + y1) / 2.0
            for j, other in enumerate(glyphs):
                if used[j]:
                    continue
                dx, dy, dw, dh = other
                if abs((dy + dh / 2.0) - centre) > max(h, dh) * 0.8:
                    continue
                if dx > x1 + 10 or dx + dw < x0 - 10:
                    continue
                x0, y0 = min(x0, dx), min(y0, dy)
                x1, y1 = max(x1, dx + dw), max(y1, dy + dh)
                used[j] = True
                changed = True
        lines.append((x0, y0, x1, y1))
    return lines


@dataclass
class _State:
    hp: float = UNKNOWN_HP
    last_number: float = 0.0
    pending_drop: float | None = None
    pending_since: float = 0.0
    recover_since: float | None = None
    rubble: bool = False


class TowerHPReader:
    # A failed tight box triggers a digit search at most this often.
    AUTO_INTERVAL = 1.0
    # A king draws no number until it is first hit, and a tower this camera
    # cannot measure is probably not on screen at all. Searching either one
    # every frame is wasted work almost every time.
    AUTO_INTERVAL_SLOW = 3.0
    # A search never needs more than a handful of text lines; this bounds the
    # work done while the match is live.
    AUTO_LINES = 3
    # Padding tried around a located text line. The line is tight around the
    # glyphs; the reader wants a little dark margin around them.
    AUTO_PADS = (4, 5, 6, 7)

    def __init__(self, digits, boxes, auto_regions=None) -> None:
        self._digits = digits
        # One measured box set per arena camera. The reader picks the layout
        # that reads the most real numbers, so 1v1 and 2v2 both work.
        if isinstance(boxes, dict):
            boxes = [boxes]
        self._layouts = [dict(b) for b in boxes]
        self._boxes = self._layouts[0]
        self._active = 0
        self._state = {k: _State() for k in self._boxes}
        # Tower levels are per player: our level 10 princess and their level
        # 12 one are different HP totals, so each side learns its own.
        self._levels: dict[str, int | None] = {"ally": None, "enemy": None}
        self._king_seen = {"ally": False, "enemy": False}
        # Wider search areas for when the tight boxes miss the digits, e.g.
        # because the camera sits a few pixels off in this match. One set per
        # layout, aligned by index.
        if auto_regions:
            if isinstance(auto_regions, dict):
                auto_regions = [auto_regions]
            self._auto = [dict(r) for r in auto_regions]
        else:
            self._auto = None
        # Box found by the last successful search, in full-frame pixels.
        self._auto_box: dict[str, tuple[int, int, int, int]] = {}
        self._auto_at: dict[str, float] = {}
        # A game update can move the arena camera: the tight box then misses
        # a number that is plainly on screen. The offset that does read is
        # remembered for the rest of the match.
        self._shift: dict[str, tuple[int, int]] = {}
        self._shift_at: dict[str, float] = {}
        # A candidate from one search has to read the same on the next one
        # before it is believed: arena art can fool the model for a moment,
        # and a wrong tower HP is worse than no reading.
        self._shift_wait: dict[str, tuple[int, tuple[int, int]]] = {}

    def reset(self) -> None:
        self._state = {k: _State() for k in self._boxes}
        self._active = 0
        self._levels = {"ally": None, "enemy": None}
        self._king_seen = {"ally": False, "enemy": False}
        self._auto_box.clear()
        self._auto_at.clear()
        self._shift.clear()
        self._shift_at.clear()
        self._shift_wait.clear()

    def clear(self) -> None:
        """The match is over: show zeros instead of last match's numbers."""
        for st in self._state.values():
            st.hp = 0.0
            st.last_number = 0.0
            st.pending_drop = None
            st.pending_since = 0.0
            st.recover_since = None
            st.rubble = False
        self._auto_box.clear()
        self._auto_at.clear()
        self._shift.clear()
        self._shift_at.clear()
        self._shift_wait.clear()

    def latest(self) -> dict[str, float]:
        return {k: (0.0 if s.rubble else s.hp) for k, s in self._state.items()}

    def run(self, shot: np.ndarray, now: float | None = None) -> dict[str, float]:
        now = time.monotonic() if now is None else now
        h, w = shot.shape[:2]

        live = [k for k, s in self._state.items() if not s.rubble]
        if not live:
            return self.latest()

        # Try the active camera layout first, then the other one. The layout
        # that reads more princess numbers (then more numbers overall) wins;
        # ties keep the current layout so it does not flicker.
        best = None
        order = [self._active] + [
            i for i in range(len(self._layouts)) if i != self._active
        ]
        for idx in order:
            boxes = self._layouts[idx]
            keys = [k for k in live if _measurable(boxes[k])]
            crops = [
                shot[max(0, boxes[k][1]):min(h, boxes[k][3]),
                     max(0, boxes[k][0]):min(w, boxes[k][2])]
                for k in keys
            ]
            numbers = [
                n if self._plausible(k, n) else None
                for k, n in zip(keys, self._digits.read_many(crops))
            ]
            princess = sum(
                1 for k, n in zip(keys, numbers)
                if n is not None and "princess" in k
            )
            valid = sum(1 for n in numbers if n is not None)
            score = (princess, valid)
            if best is None or score > best[0]:
                best = (score, idx, keys, numbers, crops)
        previous = self._active
        _, idx, keys, numbers, crops = best
        self._active = idx
        if idx != previous:
            # A box or offset found in one camera is meaningless in the other.
            self._auto_box.clear()
            self._shift.clear()
            self._shift_wait.clear()

        readings: dict[str, tuple[np.ndarray | None, int | None]] = {
            key: (crop, number)
            for key, crop, number in zip(keys, crops, numbers)
        }
        # Any tower the tight boxes could not read gets a search for its
        # digits inside the wider region. Cameras sit a few pixels off the
        # calibrated boxes between matches, and a fixed box can miss a number
        # that is plainly on screen.
        for key, st in self._state.items():
            if st.rubble:
                continue
            if readings.get(key, (None, None))[1] is not None:
                continue
            # A box that read last second is tried again first: one crop.
            shift = self._shift.get(key)
            if shift is not None:
                crop, value = self._box_read(shot, key, shift)
                if value is not None:
                    readings[key] = (crop, value)
                    continue
            # Otherwise hunt for the box the number actually sits in. A game
            # update moves the camera, and a calibrated box alone then reads
            # nothing for a whole match.
            found = self._shift_search(key, shot, now)
            if found is not None:
                value, shift, crop = found
                self._shift[key] = shift
                readings[key] = (crop, value)
                continue
            found = self._auto_read(key, shot, now)
            if found is None:
                continue
            value, line_crop = found
            tight = readings.get(key, (None, None))[0]
            readings[key] = (
                tight if tight is not None and tight.size else line_crop,
                value,
            )

        for key, (crop, number) in readings.items():
            st = self._state[key]
            if crop is None or crop.size == 0:
                continue
            enemy = "enemy" in key
            side = "enemy" if enemy else "ally"
            share = bar_share(crop, enemy)

            if number is None:
                # Only call a tower destroyed after a number was actually
                # read and then stayed missing. Otherwise a box that misses
                # the digits for one frame would report a live tower as 0.
                if (
                    "princess" in key
                    and st.last_number > 0
                    and now - st.last_number > RUBBLE_SECONDS
                    and share < BAR_SHARE
                ):
                    st.rubble = True
                    st.hp = 0.0
                # Until it's first hit a king tower draws no number, only its
                # badge; once that side's level is known it's simply full.
                level = self._levels[side]
                if (
                    "king" in key
                    and not self._king_seen[side]
                    and st.hp == UNKNOWN_HP
                    and level is not None
                ):
                    st.hp = float(FULL_HP["king"][level - 1])
                continue
            kind = "king" if "king" in key else "princess"
            if not self._plausible(key, number):
                continue
            if kind == "princess":
                # That side's level is learnt once, from a full tower near
                # the start. A damaged number can equal a lower level's full
                # HP, so never re-infer it later.
                if self._levels[side] is None:
                    level = _level_at_full(number)
                    if level is not None:
                        self._levels[side] = level
            else:
                self._king_seen[side] = True
            # The digits are drawn on the bar and the box is tight around
            # them, so a confident number is taken even when the arena's
            # bar colours differ from the ones bar_share was tuned for.
            st.last_number = now
            self._accept(st, float(number), now)

        return self.latest()

    def _plausible(self, key: str | None, number: int | None) -> bool:
        """Reject badges and arena text, which are not tower HP."""
        if number is None:
            return False
        if key is None:
            return 0 < number <= max(FULL_HP["king"])
        kind = "king" if "king" in key else "princess"
        level = self._levels["enemy" if "enemy" in key else "ally"]
        cap = (
            FULL_HP[kind][level - 1]
            if level is not None
            else max(FULL_HP[kind])
        )
        # A value above the tower's full HP is level badge or arena text,
        # never HP. Until a side's level is known the largest full HP in the
        # game is the cap, so a high-level enemy tower is never rejected
        # just because our own towers are lower level.
        if number > cap:
            return False
        # Level badges ("11") and stray arena text are small numbers. A tower
        # below 100 HP still draws its number, but a misread at that size is
        # far more likely than a real value that low, and the rubble rule
        # catches a destroyed tower anyway. Rejecting them stops a badge or
        # the timer being shown as tower health.
        if number < 100:
            return False
        return True

    # Offsets around the calibrated box, in pixels, tried in this order. A
    # camera change moves a number by tens of pixels, never hundreds, so this
    # small grid covers it without scanning the whole tower region.
    SHIFT_X = (0, -8, 8, -16, 16, -24, 24)
    SHIFT_Y = (0, -12, 12, -24, 24, -36, 36)
    SHIFT_INTERVAL = 1.5

    def _box_read(
        self, shot: np.ndarray, key: str, shift: tuple[int, int]
    ) -> tuple[np.ndarray | None, int | None]:
        """Read one tower's number at a known offset from its calibrated box."""
        boxes = self._layouts[min(self._active, len(self._layouts) - 1)]
        box = boxes.get(key)
        if box is None:
            return None, None
        x0, y0, x1, y1 = box
        dx, dy = shift
        crop = self._crop(shot, (x0 + dx, y0 + dy, x1 + dx, y1 + dy))
        if crop.size == 0:
            return None, None
        value = self._digits.read(crop)
        return crop, (value if self._plausible(key, value) else None)

    def _shift_search(
        self, key: str, shot: np.ndarray, now: float
    ) -> tuple[int, tuple[int, int], np.ndarray] | None:
        """Find the box the tower's number moved to after a camera change."""
        last = self._shift_at.get(key)
        # A king only draws a number once it has been hit, so searching for
        # one is mostly wasted work: try it far less often than a princess.
        interval = self.SHIFT_INTERVAL * 4 if "king" in key else self.SHIFT_INTERVAL
        if last is not None and now - last < interval:
            return None
        self._shift_at[key] = now
        boxes = self._layouts[min(self._active, len(self._layouts) - 1)]
        box = boxes.get(key)
        if box is None or not _measurable(box):
            return None
        x0, y0, x1, y1 = box
        crops: list[np.ndarray] = []
        shifts: list[tuple[int, int]] = []
        for dy in self.SHIFT_Y:
            for dx in self.SHIFT_X:
                crop = self._crop(shot, (x0 + dx, y0 + dy, x1 + dx, y1 + dy))
                if crop.shape[0] < 8 or crop.shape[1] < 8:
                    continue
                crops.append(crop)
                shifts.append((dx, dy))
        if not crops:
            return None
        # One batched inference for the whole grid. A real number reads the
        # same from several neighbouring windows; arena art the model
        # misreads usually does so once, so only a value two windows agree on
        # is trusted.
        results = self._digits.read_many(crops)
        votes: dict[int, list[int]] = {}
        for i, value in enumerate(results):
            if self._plausible(key, value):
                votes.setdefault(int(value), []).append(i)
        if not votes:
            return None
        value, hits = max(
            votes.items(),
            key=lambda kv: (len(kv[1]), -abs(shifts[kv[1][0]][0]))
        )
        if len(hits) < 2:
            return None
        best = hits[0]
        # Believe it only once a second search finds the same number.
        pending = self._shift_wait.get(key)
        if pending is None or pending[0] != value:
            self._shift_wait[key] = (value, shifts[best])
            return None
        self._shift_wait.pop(key, None)
        return value, shifts[best], crops[best]

    @staticmethod
    def _clamp(shot: np.ndarray, box) -> tuple[int, int, int, int]:
        h, w = shot.shape[:2]
        x0, y0, x1, y1 = box
        return (
            max(0, min(w, int(x0))), max(0, min(h, int(y0))),
            max(0, min(w, int(x1))), max(0, min(h, int(y1))),
        )

    def _crop(self, shot: np.ndarray, box) -> np.ndarray:
        x0, y0, x1, y1 = self._clamp(shot, box)
        return shot[y0:y1, x0:x1]

    # Canonical crop sizes the digit model reads reliably. The enemy towers
    # in the full-arena camera draw their HP number tiny (about 7 px tall),
    # which the model can't read at native size; resizing the glyphs to the
    # same shape as the training crops makes them readable again.
    AUTO_SIZES = ((44, 20), (48, 24), (40, 18), (52, 24))

    @staticmethod
    def _padded(shot: np.ndarray, box, pad: int) -> np.ndarray | None:
        h, w = shot.shape[:2]
        x0, y0, x1, y1 = box
        sx0, sy0 = max(0, x0 - pad), max(0, y0 - pad)
        sx1, sy1 = min(w, x1 + pad), min(h, y1 + pad)
        if sx1 - sx0 < 8 or sy1 - sy0 < 6:
            return None
        return shot[sy0:sy1, sx0:sx1]

    def _line_crops(self, shot: np.ndarray, box, out: list, owned: list) -> None:
        """Queue a located line's best few readings (native and rescaled)."""
        for pad in (4, 5, 6):
            crop = self._padded(shot, box, pad)
            if crop is None:
                continue
            out.append(crop)
            owned.append(box)
        crop = self._padded(shot, box, 5)
        if crop is None:
            return
        # The same glyphs at a size the model was trained on. The enemy
        # towers' numbers are tiny in the full-arena camera.
        for tw, th in self.AUTO_SIZES:
            out.append(cv2.resize(crop, (tw, th), interpolation=cv2.INTER_NEAREST))
            owned.append(box)

    def _read_box(self, shot: np.ndarray, box, key: str | None = None) -> int | None:
        """Read the digits in a located line, trying a little padding."""
        # Fast path: the crop at a little padding, one inference at a time.
        # This is what a cached box needs on almost every frame.
        for pad in self.AUTO_PADS:
            crop = self._padded(shot, box, pad)
            if crop is None:
                continue
            value = self._digits.read(crop)
            if self._plausible(key, value):
                return value
        # Slow path only when the native crop geometry is wrong: rescale the
        # glyphs to a training-sized crop, one batch.
        crop = self._padded(shot, box, 5)
        if crop is None:
            return None
        scaled = [
            cv2.resize(crop, (tw, th), interpolation=cv2.INTER_NEAREST)
            for tw, th in self.AUTO_SIZES
        ]
        for value in self._digits.read_many(scaled):
            if self._plausible(key, value):
                return value
        return None

    def _plausible_value(self, value: int | None) -> bool:
        return value is not None and 0 < value <= max(FULL_HP["king"])

    def _auto_read(
        self, key: str, shot: np.ndarray, now: float
    ) -> tuple[int, np.ndarray] | None:
        """Find a tower's HP number anywhere inside its search region."""
        if self._auto is None:
            return None
        index = min(self._active, len(self._auto) - 1)
        region = self._auto[index].get(key)
        if region is None:
            region = self._auto[0].get(key)
        if region is None:
            return None

        # Once a line has been found, re-read just that box; it is one small
        # crop per frame and survives the arena moving slightly.
        box = self._auto_box.get(key)
        if box is not None:
            value = self._read_box(shot, box, key)
            if self._plausible(key, value):
                return value, self._crop(shot, box)
            self._auto_box.pop(key, None)
            # The line moved or vanished; wait one interval before searching
            # the whole region again.
            self._auto_at[key] = now
            return None

        interval = self.AUTO_INTERVAL
        tight = self._layouts[min(self._active, len(self._layouts) - 1)].get(key)
        if "king" in key or (tight is not None and not _measurable(tight)):
            interval = self.AUTO_INTERVAL_SLOW
        last = self._auto_at.get(key)
        if last is not None and now - last < interval:
            return None
        self._auto_at[key] = now

        x0, y0, x1, y1 = self._clamp(shot, region)
        if x1 - x0 < 8 or y1 - y0 < 6:
            return None
        crop = shot[y0:y1, x0:x1]
        # One batched inference for every candidate line instead of a handful
        # of single-crop calls per line: the search runs while the match is
        # live and must not slow the game loop down.
        crops: list[np.ndarray] = []
        owners: list[tuple[int, int, int, int]] = []
        lines = 0
        for lx0, ly0, lx1, ly1 in _text_lines(crop):
            bw, bh = lx1 - lx0, ly1 - ly0
            if bw < 10 or bh < 6 or bw > 130 or bh > 30:
                continue
            # HP numbers are wider than they are tall; this drops the thin
            # highlights on the bar and other UI lines.
            if bw < bh * 1.2:
                continue
            box = (lx0 + x0, ly0 + y0, lx1 + x0, ly1 + y0)
            self._line_crops(shot, box, crops, owners)
            lines += 1
            if lines >= self.AUTO_LINES:
                break
        if not crops:
            return None
        for value, box in zip(self._digits.read_many(crops), owners):
            if self._plausible(key, value):
                self._auto_box[key] = box
                return value, self._crop(shot, box)
        return None

    @staticmethod
    def _accept(st: _State, value: float, now: float) -> None:
        if st.hp == UNKNOWN_HP:
            st.hp = value
            return
        if value > st.hp:
            if st.recover_since is None:
                st.recover_since = now
            elif now - st.recover_since >= RECOVER_SECONDS:
                st.hp = value
                st.recover_since = None
            return
        st.recover_since = None

        drop = st.hp - value
        if drop > BIG_DROP:
            if st.pending_drop is None or abs(st.pending_drop - value) > 1:
                st.pending_drop = value
                st.pending_since = now
            elif now - st.pending_since >= CONFIRM_SECONDS:
                st.hp = min(st.hp, value)
                st.pending_drop = None
            return

        if st.pending_drop is not None and value <= st.pending_drop:
            st.hp = value
            st.pending_drop = None
        elif st.pending_drop is None:
            st.hp = value

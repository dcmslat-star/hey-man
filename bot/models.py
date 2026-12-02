"""The published models, run through onnxruntime.

- DigitModel: CTC digit reader (tower HP, timer, elixir count).
- CardEmbedder: card art -> unit vector for global hand assignment.
- UnitTiles: arena grid -> per-cell unit/side probabilities + foot offsets.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import os

import cv2
import numpy as np
import onnxruntime as ort

from .units_catalog import SMALL_UNITS

CHARS = "0123456789"
MIN_CONFIDENCE = 0.80
ELIXIR_MIN_CONFIDENCE = 0.60


def _session(path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.log_severity_level = 3
    # Use the machine's cores: the unit model is the slow stage, and left to
    # one or two threads it adds a second of lag to every decision.
    threads = max(1, min(8, os.cpu_count() or 4))
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(
        str(path), opts, providers=["CPUExecutionProvider"]
    )


class DigitModel:
    """Reads a number drawn in the game's font. Returns None when unsure."""

    def __init__(self, path: Path | str, min_confidence: float = MIN_CONFIDENCE) -> None:
        self.session = _session(Path(path))
        inp = self.session.get_inputs()[0]
        self._input = inp.name
        self.canvas_hw = (int(inp.shape[1]), int(inp.shape[2]))
        self.min_confidence = min_confidence

    @staticmethod
    def decode(probs: np.ndarray, chars: str = CHARS) -> tuple[str, float]:
        best = probs.argmax(-1)
        text, prev, conf, run = "", 0, 1.0, 0.0
        for cls, p in zip(best, probs.max(-1)):
            if cls != prev:
                if prev:
                    conf = min(conf, run)
                run = 0.0
                if cls:
                    text += chars[cls - 1]
            if cls:
                run = max(run, float(p))
            prev = cls
        if prev:
            conf = min(conf, run)
        return text, conf

    def _canvas(self, crops: list[np.ndarray]) -> np.ndarray:
        h, w = self.canvas_hw
        batch = np.zeros((len(crops), h, w, 3), np.uint8)
        for image, crop in zip(batch, crops):
            if crop.size == 0:
                continue
            ch, cw = crop.shape[:2]
            if ch > h or cw > w:
                crop = cv2.resize(crop, (min(cw, w), min(ch, h)))
                ch, cw = crop.shape[:2]
            if crop.ndim == 2:
                crop = cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR)
            image[:ch, :cw] = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        return batch

    def read_many(self, crops: list[np.ndarray]) -> list[int | None]:
        if not crops:
            return []
        probs = self.session.run(None, {self._input: self._canvas(crops)})[0]
        out: list[int | None] = []
        for row in probs:
            text, conf = self.decode(row)
            out.append(int(text) if text and conf >= self.min_confidence else None)
        return out

    def read(self, crop: np.ndarray) -> int | None:
        return self.read_many([crop])[0]


class CardEmbedder:
    """Card art crop -> unit vector, comparable to shipped art vectors."""

    def __init__(self, model_path: Path | str, embeddings_path: Path | str) -> None:
        self.session = _session(Path(model_path))
        inp = self.session.get_inputs()[0]
        self._input = inp.name
        self.input_hw = (int(inp.shape[1]), int(inp.shape[2]))
        data = np.load(Path(embeddings_path))
        self.names: list[str] = [str(n) for n in data["names"].tolist()]
        self.vectors: np.ndarray = data["vectors"].astype(np.float32)
        # In-game references captured from live frames. Some cards render
        # differently in game than on the card-art CDN (Golden Knight, Bowler,
        # Pekka), so those are matched against a same-game crop as well.
        ingame = Path(embeddings_path).with_name("ingame_embeddings.npz")
        if ingame.is_file():
            try:
                extra = np.load(ingame)
                names = [str(n) for n in extra["names"].tolist()]
                vectors = extra["vectors"].astype(np.float32)
                if names and vectors.shape[0] == len(names):
                    self.names = [*self.names, *names]
                    self.vectors = np.vstack([self.vectors, vectors])
            except (OSError, ValueError, KeyError):
                pass

    def embed(self, crops: list[np.ndarray]) -> np.ndarray:
        h, w = self.input_hw
        batch = np.stack([
            cv2.cvtColor(
                cv2.resize(c, (w, h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )
            for c in crops
        ])
        vecs = self.session.run(None, {self._input: batch})[0].astype(np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-8, None)

    def art_index(self) -> dict[str, int]:
        return {name: i for i, name in enumerate(self.names)}


class UnitTiles:
    """Dense per-cell unit/side map with foot-offset decoding."""

    ROWS, COLS = 32, 18
    OFFSET_CONF = 0.30
    # Tiny troops (spirits, skeletons, bats...) peak at ~0.10-0.35 where a
    # tank peaks at 0.5-0.9. A single threshold either misses them or floods
    # the arena with false tanks, so they use their own lower bar. The
    # tracker's two-frame confirmation removes the one-frame noise this adds.
    SMALL_CONF = 0.12
    # Cells whose feet land within this radius are the same unit's duplicate
    # firings on the same channel.
    MERGE_RADIUS = 0.60
    # A differently-named neighbour inside this radius is usually the model
    # hedging around one big unit; it only survives when it rates nearly as
    # strongly as the unit already kept. This is what cleans up a scrum.
    DUP_RADIUS = 0.90
    MERGE_TIGHT = 0.30
    MERGE_DUP_RATIO = 0.65
    # A tiny unit scores ~0.12-0.20 when it is the only thing being read
    # (ice spirit), but the same band is noise beside a real unit. So a weak
    # small unit is accepted only when it is standing on its own.
    SMALL_WEAK = 0.35
    SMALL_ISOLATED = 1.20
    OFFSETS = "foot_offsets"
    def __init__(
        self,
        path: Path | str,
        units: list[str],
        flyers: frozenset[str],
        view_hw: tuple[int, int],
    ) -> None:
        self.session = _session(Path(path))
        self._input = self.session.get_inputs()[0].name
        inp = self.session.get_inputs()[0]
        # The crop is resized to the model's own input size.
        self.view_hw = (int(inp.shape[1]), int(inp.shape[2]))
        outs = self.session.get_outputs()
        self._probs_name = outs[0].name
        _, channels, rows, cols = outs[0].shape
        if not isinstance(channels, int) or channels % 2:
            raise ValueError(f"unit model has {channels} output channels")
        self.sub = int(rows) // self.ROWS
        self.cell_rows = int(rows)
        self.cell_cols = int(cols)
        self.channels = int(channels)
        self.known_units = units[: self.channels // 2]
        self.flyers = flyers
        self._small = np.array(
            [u in SMALL_UNITS for u in self.known_units], dtype=bool
        )
        # Channels are (unit side) pairs: repeat so each unit's ally and
        # enemy channel share the same floor.
        self._small_channels = np.repeat(self._small, 2)
        self._offset_name = next(
            (o.name for o in outs if o.name == self.OFFSETS), outs[-1].name
        )
        self._air = np.array(
            [u in flyers for u in self.known_units], dtype=bool
        )

    def is_air(self, unit_index: int) -> bool:
        return bool(self._air[unit_index]) if unit_index < len(self._air) else False

    # Minimum score a favoured unit must have on a cell before an out-of-deck
    # channel's higher score is promoted onto it.
    RENAME_FLOOR = 0.05

    @classmethod
    def _name_from(
        cls,
        side: np.ndarray,
        favoured: np.ndarray,
        others: float,
        min_score: float = 0.0,
    ) -> np.ndarray:
        """One side's probabilities, renamed in favour of ``favoured``.

        On each cell the strongest channel is the chance a unit of this side
        stands there. Which unit it is goes by the model's ratings, with every
        unit that isn't favoured rated at ``others`` times its own. This lets
        a partly known deck clean up out-of-deck noise without blinding the
        detector to a card it hasn't seen yet.
        """
        if not favoured.size:
            return side
        weight = np.full(len(side), others, dtype=side.dtype)
        weight[favoured] = 1.0
        if others > 0:
            best = np.argmax(side * weight[:, None, None], axis=0)
        else:
            best = favoured[np.argmax(side[favoured], axis=0)]
        named = np.zeros_like(side)
        named[favoured] = side[favoured]
        rows, cols = np.indices(best.shape)
        best_scores = side[best, rows, cols]
        named[best, rows, cols] = np.where(
            best_scores >= min_score,
            np.maximum(best_scores, side.max(axis=0)),
            best_scores,
        )
        return named

    def _indices(self, names: set[str] | None) -> np.ndarray:
        if not names:
            return np.empty(0, dtype=np.int64)
        return np.array(
            [i for i, unit in enumerate(self.known_units) if unit in names],
            dtype=np.int64,
        )

    def name_allies(self, probs: np.ndarray, deck_units: set[str] | None) -> np.ndarray:
        """Name our units from the deck: the model only has to see that one
        of ours is on a cell, not which. With no deck nothing changes."""
        favoured = self._indices(deck_units)
        if not favoured.size:
            return probs
        out = probs.copy()
        out[0::2] = self._name_from(
            probs[0::2], favoured, 0.0, self.RENAME_FLOOR
        )
        return out

    def name_enemies(
        self,
        probs: np.ndarray,
        possible: set[str] | None,
        others: float,
    ) -> np.ndarray:
        """Name enemy units in favour of the opponent's known cards. A unit
        they may have but haven't been seen playing has to rate twice as
        high when their deck is still incomplete, and not at all once it is
        complete."""
        favoured = self._indices(possible)
        if not favoured.size:
            return probs
        out = probs.copy()
        out[1::2] = self._name_from(
            probs[1::2], favoured, others, self.RENAME_FLOOR
        )
        return out

    def raw(self, view: np.ndarray) -> tuple[np.ndarray, np.ndarray | None]:
        h, w = self.view_hw
        batch = np.ascontiguousarray(
            cv2.cvtColor(
                cv2.resize(view, (w, h), interpolation=cv2.INTER_AREA),
                cv2.COLOR_BGR2RGB,
            )[None]
        )
        try:
            probs, offsets = self.session.run(
                [self._probs_name, self._offset_name], {self._input: batch}
            )
            return probs[0], offsets[0]
        except Exception:
            probs = self.session.run([self._probs_name], {self._input: batch})[0]
            return probs[0], None

    def decode(self, probs: np.ndarray, offsets: np.ndarray | None, blocked: np.ndarray):
        """Returns [(side, channel, cell_row, cell_col, tile_x, tile_y)]."""
        p = probs.copy()
        if blocked is not None:
            p[blocked] = 0.0
        rows, cols = p.shape[1], p.shape[2]

        floor = np.full(p.shape[0], self.OFFSET_CONF, dtype=np.float32)
        floor[self._small_channels] = self.SMALL_CONF
        idx = np.argwhere(p > floor[:, None, None])
        order = sorted(idx.tolist(), key=lambda t: -float(p[t[0], t[1], t[2]]))

        # Best score per (side, transport layer) on every cell. Two channels
        # on one cell share its foot offset, so only the winner there can be
        # a real unit; the rest are the same unit read under another name.
        best: dict[tuple[int, bool], np.ndarray] = {}
        for channel in range(p.shape[0]):
            key = (channel % 2, self.is_air(channel // 2))
            if key in best:
                np.maximum(best[key], p[channel], out=best[key])
            else:
                best[key] = p[channel].copy()

        # (row, col, air, side, channel, score)
        kept: list[tuple[float, float, bool, int, int, float]] = []
        found: list[tuple[int, int, int, int, float, float]] = []
        merge_r = self.MERGE_RADIUS * self.sub
        dup_r = self.DUP_RADIUS * self.sub
        tight_r = self.MERGE_TIGHT * self.sub
        iso_r = self.SMALL_ISOLATED * self.sub
        for channel, row, col in order:
            air = self.is_air(channel // 2)
            side = channel % 2
            score = float(p[channel, row, col])
            if score < float(best[(side, air)][row, col]) - 1e-6:
                continue
            if offsets is not None:
                fr = row + float(offsets[0, row, col])
                fc = col + float(offsets[1, row, col])
            else:
                fr, fc = float(row), float(col)
            fr = float(np.clip(fr, 0, rows - 1))
            fc = float(np.clip(fc, 0, cols - 1))
            if blocked is not None and blocked[channel, int(fr), int(fc)]:
                continue
            # Merge only within the same side and transport layer, so an
            # enemy standing where one of ours is (or where the other side's
            # channel also fired) is not suppressed. Same spots across the
            # two sides are two different units.
            duplicate = False
            for k in kept:
                if air != k[2] or side != k[3]:
                    continue
                dr = abs(fr - k[0])
                dc = abs(fc - k[1])
                radius = merge_r if channel == k[4] else dup_r
                if dr >= radius or dc >= radius:
                    continue
                if channel == k[4] or (dr < tight_r and dc < tight_r):
                    duplicate = True
                    break
                if score < self.MERGE_DUP_RATIO * k[5]:
                    duplicate = True
                    break
            if (
                not duplicate
                and self._small[channel // 2]
                and score < self.SMALL_WEAK
            ):
                # A weak small read is usually noise when it sits on a big
                # unit's sprite, so require it to stand clear of one. It is
                # *not* noise when it sits beside another small unit: three
                # skeletons spawn together and each reads weakly, and the
                # old "must stand alone" rule threw two of them away.
                near = iso_r * 0.5
                for k in kept:
                    if side != k[3]:
                        continue
                    if self._small[k[4] // 2]:
                        continue
                    if abs(fr - k[0]) < near and abs(fc - k[1]) < near:
                        duplicate = True
                        break
            if duplicate:
                continue
            kept.append((fr, fc, air, side, channel, score))
            tile_x = fc / self.sub
            tile_y = self.ROWS - 1 - fr / self.sub
            found.append((side, channel, row, col, tile_x, tile_y))
        return found

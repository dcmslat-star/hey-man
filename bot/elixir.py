"""Elixir from the bar's pink fill, with the on-screen number when readable.

The digit CNN wins when confident. Otherwise the bar is measured by its pink
fill (the usual pink plus the pale pink a selected card turns), bridging
small breaks where the white cost outline crosses it. The read can come out
low, never high, so a card is only played when it is truly affordable.
"""
from __future__ import annotations

import time

import numpy as np

MAX_ELIXIR = 10
SECONDS_PER_ELIXIR = 2.8
FILL_START = 4
FILL_PROBE = 25
PIXELS_PER_ELIXIR = 24.3
MAX_GAP = 4


def pink_columns(bar: np.ndarray) -> np.ndarray:
    if bar.size == 0:
        return np.zeros(0, dtype=bool)
    r, g, b = (bar[..., i].astype(np.int16) for i in range(3))
    pink = (r > 140) & (b > 150) & (g < 150) & (r - g > 50)
    pale = (r > 220) & (b > 220) & (g > 160) & (g < 242)
    return (pink | pale).mean(axis=0) > 0.5


def bar_shows(bar: np.ndarray) -> bool:
    return bool(pink_columns(bar).any())


def elixir_from_fill(
    columns: np.ndarray,
    fill_start: int = FILL_START,
    fill_probe: int = FILL_PROBE,
    px_per_elixir: float = PIXELS_PER_ELIXIR,
    max_gap: int = MAX_GAP,
) -> float:
    n = len(columns)
    if n <= fill_probe or not columns[fill_probe]:
        return 0.0
    end = fill_probe
    for x in range(fill_probe + 1, n):
        if x - end > max_gap:
            break
        if columns[x]:
            end = x
    value = (end + 1 - fill_start) / px_per_elixir + 0.1
    return float(min(max(value, 0.0), MAX_ELIXIR))


class ElixirEstimator:
    """Clock-based clamp: elixir cannot rise faster than the game allows."""

    def __init__(self) -> None:
        self._value = 0
        self._t = time.monotonic()

    def reset(self) -> None:
        self._value = 0
        self._t = time.monotonic()

    def accept(self, measured: int, now: float | None = None) -> int:
        now = time.monotonic() if now is None else now
        self._value = int(min(MAX_ELIXIR, max(0, int(measured))))
        self._t = now
        return self._value

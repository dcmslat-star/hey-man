"""Tap and swipe over adb."""
from __future__ import annotations

import random
import subprocess
import time

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Input:
    def __init__(self, adb: str, device: str, jitter_px: int = 3) -> None:
        self._adb = adb
        self._device = device
        self._jitter = jitter_px

    def _jit(self, value: int) -> int:
        return value + random.randint(-self._jitter, self._jitter)

    def tap(self, x: int, y: int, delay: float = 0.08) -> None:
        subprocess.run(
            [self._adb, "-s", self._device, "shell", "input", "tap",
             str(self._jit(x)), str(self._jit(y))],
            check=False,
            creationflags=_NO_WINDOW,
        )
        time.sleep(delay)

    def drag(self, x0: int, y0: int, x1: int, y1: int, ms: int = 220) -> None:
        subprocess.run(
            [self._adb, "-s", self._device, "shell", "input", "swipe",
             str(self._jit(x0)), str(self._jit(y0)),
             str(self._jit(x1)), str(self._jit(y1)), str(ms)],
            check=False,
            creationflags=_NO_WINDOW,
        )
        time.sleep(0.12)

    def key(self, code: int) -> None:
        """Send an Android key event (4 = BACK)."""
        subprocess.run(
            [self._adb, "-s", self._device, "shell", "input", "keyevent", str(code)],
            check=False,
            creationflags=_NO_WINDOW,
        )
        time.sleep(0.12)

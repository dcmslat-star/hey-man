"""Screen capture over adb."""
from __future__ import annotations

import struct
import subprocess

import cv2
import numpy as np

from . import mumu

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class Screen:
    def __init__(self, adb: str | None, device: str | None) -> None:
        self.adb = mumu.find_adb() if adb in (None, "", "auto") else adb
        self.device = device or mumu.connect(self.adb)
        self._size: tuple[int, int] | None = None

    def capture(self) -> np.ndarray:
        # Raw screencap is ~3x faster than PNG: no compression on the device
        # and no PNG decode on the host. At ~2.5 frames a second the tracker
        # sees a moving troop often enough to follow it, which PNG never did.
        raw = subprocess.run(
            [self.adb, "-s", self.device, "exec-out", "screencap"],
            capture_output=True,
            check=True,
            creationflags=_NO_WINDOW,
        ).stdout
        frame = self._decode_raw(raw)
        if frame is None:
            # Older devices answer raw with a format we don't know: fall back
            # to a PNG grab so capture never breaks.
            raw = subprocess.run(
                [self.adb, "-s", self.device, "exec-out", "screencap", "-p"],
                capture_output=True,
                check=True,
                creationflags=_NO_WINDOW,
            ).stdout
            frame = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise RuntimeError("screencap returned no decodable frame")
        self._size = (frame.shape[1], frame.shape[0])
        return frame

    @staticmethod
    def _decode_raw(raw: bytes) -> np.ndarray | None:
        """Decode a raw screencap (RGBA_8888) into a BGR frame."""
        if len(raw) < 12:
            return None
        try:
            w, h, _fmt = struct.unpack("<III", raw[:12])
        except struct.error:
            return None
        if w <= 0 or h <= 0 or w > 8192 or h > 8192:
            return None
        need = w * h * 4
        if len(raw) >= 16 + need:
            offset = 16  # newer Android adds a colours-space word
        elif len(raw) >= 12 + need:
            offset = 12
        else:
            return None
        buf = np.frombuffer(raw, np.uint8, count=need, offset=offset)
        return cv2.cvtColor(buf.reshape(h, w, 4), cv2.COLOR_RGBA2BGR)

    @property
    def size(self) -> tuple[int, int]:
        if self._size is None:
            self.capture()
        assert self._size is not None
        return self._size

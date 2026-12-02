"""Locate and connect MuMu Player's adb."""
from __future__ import annotations

import os
import re
import subprocess
from pathlib import Path

CANDIDATE_ROOTS = [
    r"C:\Program Files\Netease\MuMuPlayer-12.0",
    r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0",
    r"C:\Program Files\Netease\MuMuPlayer",
    r"C:\Program Files (x86)\Netease\MuMuPlayer",
    r"C:\Program Files\Netease\MuMuPlayer-6.0",
    r"D:\Program Files\Netease\MuMuPlayer-12.0",
]
PORTS = [16384, 16416, 16448, 7555]
SERIAL_RE = re.compile(r"^(\S+)\s+device$", re.MULTILINE)
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def find_adb() -> str:
    env = os.environ.get("MUMU_ADB")
    if env and Path(env).is_file():
        return env
    for root in CANDIDATE_ROOTS:
        base = Path(root)
        if not base.is_dir():
            continue
        for rel in ("shell\\adb.exe", "adb.exe", "nx_main\\adb.exe"):
            candidate = base / rel
            if candidate.is_file():
                return str(candidate)
    raise FileNotFoundError(
        "MuMu adb not found. Set MUMU_ADB to the full path of adb.exe."
    )


def _run(adb: str, *args: str) -> str:
    res = subprocess.run(
        [adb, *args],
        capture_output=True,
        text=True,
        timeout=20,
        creationflags=_NO_WINDOW,
    )
    return (res.stdout or "") + (res.stderr or "")


def connect(adb: str | None = None) -> str:
    adb = adb or find_adb()
    _run(adb, "start-server")
    last_error = ""
    for port in PORTS:
        serial = f"127.0.0.1:{port}"
        out = _run(adb, "connect", serial)
        if "connected" not in out.lower() and "already" not in out.lower():
            last_error = out.strip()
            continue
        for match in SERIAL_RE.finditer(_run(adb, "devices")):
            if match.group(1) == serial:
                return serial
        last_error = f"{serial}: connected but not listed"
    raise RuntimeError(f"No MuMu device found (last: {last_error})")

"""Find an emulator, connect to it, and check the game is on screen.

Android emulators each ship their own adb and listen on their own port, so
discovery is: locate every known adb binary, ask each one for its device
list, and connect the standard ports when nothing is listed.
"""
from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

PACKAGE = "com.supercell.clashroyale"

# (name, [adb candidate paths], [ports])
EMULATORS: list[tuple[str, list[str], list[int]]] = [
    (
        "MuMu Player 12",
        [
            r"C:\Program Files\Netease\MuMuPlayer-12.0\shell\adb.exe",
            r"C:\Program Files\Netease\MuMuPlayerGlobal-12.0\shell\adb.exe",
            r"C:\Program Files\Netease\MuMuPlayer-12.0\nx_main\adb.exe",
            r"C:\Program Files\Netease\MuMuPlayer\shell\adb.exe",
            r"C:\Program Files\Netease\MuMuPlayer\nx_main\adb.exe",
            r"C:\Program Files (x86)\Netease\MuMuPlayer\shell\adb.exe",
        ],
        [16384, 16416, 16448],
    ),
    (
        "MuMu Player 6",
        [r"C:\Program Files\Netease\MuMuPlayer-6.0\shell\adb.exe"],
        [7555],
    ),
    (
        "LDPlayer 9",
        [
            r"C:\LDPlayer\LDPlayer9\adb.exe",
            r"D:\LDPlayer\LDPlayer9\adb.exe",
            r"C:\Program Files\LDPlayer\LDPlayer9\adb.exe",
        ],
        [5555, 5557, 5559],
    ),
    (
        "BlueStacks 5",
        [
            r"C:\Program Files\BlueStacks_nxt\HD-Adb.exe",
            r"C:\Program Files\BlueStacks\HD-Adb.exe",
        ],
        [5555, 5565, 5575],
    ),
    (
        "Nox",
        [
            r"C:\Program Files\Nox\bin\adb.exe",
            r"C:\Program Files (x86)\Nox\bin\adb.exe",
        ],
        [62001, 62025, 62026],
    ),
    (
        "MEmu",
        [r"C:\Program Files\Microvirt\MEmu\adb.exe"],
        [21503, 21513],
    ),
]

DEVICE_RE = re.compile(r"^(\S+)\s+device$", re.MULTILINE)
# The release exe is a windowed app; without this every adb call would flash
# its own console window (input taps call adb dozens of times per match).
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class AdbCandidate:
    name: str
    adb: str
    ports: list[int] = field(default_factory=list)


@dataclass
class DeviceInfo:
    serial: str
    adb: str
    emulator: str
    model: str = ""
    android: str = ""
    resolution: tuple[int, int] = (0, 0)
    package_installed: bool = False
    package_running: bool = False
    foreground: str = ""


def _run(adb: str, *args: str, timeout: float = 20.0) -> str:
    try:
        res = subprocess.run(
            [adb, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            creationflags=_NO_WINDOW,
        )
        return (res.stdout or "") + (res.stderr or "")
    except (OSError, subprocess.SubprocessError):
        return ""


def find_adbs() -> list[AdbCandidate]:
    out: list[AdbCandidate] = []
    seen: set[str] = set()

    env = os.environ.get("MUMU_ADB")
    if env and Path(env).is_file():
        out.append(AdbCandidate("MUMU_ADB override", env, [16384, 7555]))
        seen.add(env.lower())

    for name, paths, ports in EMULATORS:
        for path in paths:
            if Path(path).is_file() and path.lower() not in seen:
                out.append(AdbCandidate(name, path, ports))
                seen.add(path.lower())

    local = Path.home() / "AppData" / "Local" / "Android" / "Sdk" / "platform-tools" / "adb.exe"
    if local.is_file() and str(local).lower() not in seen:
        out.append(AdbCandidate("Android platform-tools", str(local), []))

    if not out:
        out.append(AdbCandidate("adb on PATH", "adb", [16384, 7555, 5555]))

    return out


def list_devices(adb: str) -> list[str]:
    return [m.group(1) for m in DEVICE_RE.finditer(_run(adb, "devices"))]


def connect_candidate(candidate: AdbCandidate) -> str | None:
    """Return a serial with a live device behind it, or None."""
    _run(candidate.adb, "start-server")
    live = list_devices(candidate.adb)
    if live:
        return live[0]
    for port in candidate.ports:
        serial = f"127.0.0.1:{port}"
        _run(candidate.adb, "connect", serial)
        if serial in list_devices(candidate.adb):
            return serial
    return None


def describe(serial: str, adb: str) -> DeviceInfo:
    info = DeviceInfo(serial=serial, adb=adb, emulator="")
    info.model = _run(adb, "-s", serial, "shell", "getprop", "ro.product.model").strip()
    info.android = _run(adb, "-s", serial, "shell", "getprop", "ro.build.version.release").strip()
    size_line = _run(adb, "-s", serial, "shell", "wm", "size").strip()
    # With "Match model resolution" on, Android reports both the physical
    # panel and the override; the override is what screencap actually returns.
    match = re.search(r"Override size:\s*(\d+)x(\d+)", size_line)
    if match is None:
        match = re.search(r"(\d+)x(\d+)", size_line)
    if match:
        info.resolution = (int(match.group(1)), int(match.group(2)))

    packages = _run(adb, "-s", serial, "shell", "pm", "list", "packages", PACKAGE)
    info.package_installed = PACKAGE in packages

    focused = _run(adb, "-s", serial, "shell", "dumpsys", "window")
    for line in focused.splitlines():
        if "mCurrentFocus" in line or "mFocusedApp" in line:
            if PACKAGE in line:
                info.package_running = True
            info.foreground = line.split("u0 ")[-1].strip()[:80]
    if PACKAGE in focused:
        info.package_running = True
    return info


def discover() -> list[DeviceInfo]:
    """Every emulator that answers, described."""
    found: list[DeviceInfo] = []
    for candidate in find_adbs():
        serial = connect_candidate(candidate)
        if serial is None:
            continue
        info = describe(serial, candidate.adb)
        info.emulator = candidate.name
        found.append(info)
    return found


def launch_game(adb: str, serial: str) -> bool:
    out = _run(adb, "-s", serial, "shell", "monkey", "-p", PACKAGE,
               "-c", "android.intent.category.LAUNCHER", "1")
    return "No activities found" not in out and "aborted" not in out.lower()


def in_game(adb: str, serial: str) -> bool:
    focused = _run(adb, "-s", serial, "shell", "dumpsys", "window")
    return PACKAGE in focused


def set_resolution(adb: str, serial: str, width: int = 720, height: int = 1280) -> bool:
    """Force the emulator resolution the models were trained on."""
    _run(adb, "-s", serial, "shell", "wm", "size", f"{width}x{height}")
    size_line = _run(adb, "-s", serial, "shell", "wm", "size")
    return f"{width}x{height}" in size_line


def reset_resolution(adb: str, serial: str) -> None:
    _run(adb, "-s", serial, "shell", "wm", "size", "reset")

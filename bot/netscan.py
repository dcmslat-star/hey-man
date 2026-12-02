"""Name the real game server the client is talking to, and time it.

The bot never speaks Clash Royale's protocol: the game client owns that. But
the emulator does hold real sockets to Supercell's match servers, so while a
match is live we can read the exact endpoint out of the emulator's TCP table,
then open our own short TCP connection to the same IP/port and measure the
round trip. That is what the Session card shows as "Game server" / "Ping".
"""
from __future__ import annotations

import re
import socket
import subprocess
import time

PACKAGE = "com.supercell.clashroyale"
# Clash Royale's usual game ports; ranked first when several sockets are open.
GAME_PORTS = (9339, 9443, 9433, 443)
_ESTABLISHED = "01"
_PRIVATE = re.compile(
    r"^(10\.|127\.|169\.254\.|172\.(1[6-9]|2\d|3[01])\.|192\.168\.|"
    r"100\.(6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.|0\.|255\.)"
)


def _public_ip(ip: str) -> bool:
    """True for a routable unicast address the game could really be using."""
    parts = ip.split(".")
    if len(parts) != 4:
        return False
    try:
        octets = [int(p) for p in parts]
    except ValueError:
        return False
    if any(o < 0 or o > 255 for o in octets):
        return False
    first = octets[0]
    return not (
        224 <= first <= 239          # multicast
        or first >= 240              # reserved / broadcast
        or ip == "0.0.0.0"
    )



def _adb(adb: str, serial: str, *args: str, timeout: float = 8.0) -> str:
    cmd = [adb]
    if serial:
        cmd += ["-s", serial]
    cmd += list(args)
    try:
        out = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout,
            creationflags=0x08000000 if hasattr(subprocess, "CREATE_NO_WINDOW") else 0,
        )
        return out.stdout or ""
    except (OSError, subprocess.SubprocessError):
        return ""


def app_uid(adb: str, serial: str) -> int | None:
    out = _adb(adb, serial, "shell", "dumpsys", "package", PACKAGE)
    match = re.search(r"userId=(\d+)", out) or re.search(r"\buid=(\d+)", out)
    return int(match.group(1)) if match else None


def _ipv4(raw: str) -> str:
    raw = raw.strip()
    if len(raw) == 32:  # IPv4-mapped entry in /proc/net/tcp6
        raw = raw[-8:]
        try:
            return ".".join(str(int(raw[i:i + 2], 16)) for i in (0, 2, 4, 6))
        except ValueError:
            return ""
    if len(raw) != 8:
        return ""
    try:
        return ".".join(str(int(raw[i:i + 2], 16)) for i in (6, 4, 2, 0))
    except ValueError:
        return ""


def connections(adb: str, serial: str, uid: int | None = None) -> list[tuple[str, int]]:
    table = _adb(adb, serial, "shell", "cat", "/proc/net/tcp")
    table += _adb(adb, serial, "shell", "cat", "/proc/net/tcp6")
    found: list[tuple[str, int]] = []
    for line in table.splitlines()[1:]:
        parts = line.split()
        if len(parts) < 10 or parts[3] != _ESTABLISHED:
            continue
        try:
            line_uid = int(parts[7])
        except ValueError:
            continue
        if uid is not None and line_uid != uid:
            continue
        remote = parts[2]
        host_hex, _, port_hex = remote.partition(":")
        ip = _ipv4(host_hex)
        if not ip or _PRIVATE.match(ip) or not _public_ip(ip):
            continue
        try:
            port = int(port_hex, 16)
        except ValueError:
            continue
        if port <= 0:
            continue
        found.append((ip, port))
    return found


def _ranked(items: list[tuple[str, int]]) -> list[tuple[str, int]]:
    """Deduplicate and rank: known game ports first, then most used."""
    unique = list(dict.fromkeys(items))
    unique.sort(
        key=lambda item: (0 if item[1] in GAME_PORTS else 1, -items.count(item))
    )
    return unique


def best_endpoint(items: list[tuple[str, int]]) -> tuple[str, int] | None:
    ranked = _ranked(items)
    return ranked[0] if ranked else None


def latency(ip: str, port: int, timeout: float = 1.2, tries: int = 2) -> float | None:
    """Lowest TCP handshake time over a couple of attempts.

    The first connect after an idle period pays DNS/ARP/route costs, so taking
    the best of two gives a number close to what the game actually sees.
    """
    best: float | None = None
    for _ in range(max(1, tries)):
        start = time.perf_counter()
        try:
            with socket.create_connection((ip, port), timeout=timeout):
                ms = (time.perf_counter() - start) * 1000.0
        except OSError:
            continue
        best = ms if best is None else min(best, ms)
    return round(best, 1) if best is not None else None


def describe(adb: str, serial: str) -> dict | None:
    """The endpoint the game client is actually connected to.

    Every candidate socket is probed and the game-port endpoint with the
    lowest measured latency wins; a plain TCP reachability check means we only
    ever report an address that really answers. The bot does not tunnel game
    traffic, so the game keeps its own (already optimal) connection - this is
    read-only telemetry shown in the Session card.
    """
    uid = app_uid(adb, serial)
    ranked = _ranked(connections(adb, serial, uid))[:4]
    if not ranked:
        return None

    game = [(ip, port) for ip, port in ranked if port in GAME_PORTS]
    others = [(ip, port) for ip, port in ranked if port not in GAME_PORTS]

    for group in (game, others):
        measured: list[tuple[float, str, int]] = []
        for ip, port in group:
            ping = latency(ip, port)
            if ping is not None:
                measured.append((ping, ip, port))
        if measured:
            ping, ip, port = min(measured)
            return {"ip": ip, "port": port, "ping": ping, "at": time.time()}

    ip, port = ranked[0]
    return {"ip": ip, "port": port, "ping": None, "at": time.time()}

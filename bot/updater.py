"""Self-update for the packaged exe.

One file is published forever: the app checks a single JSON manifest, pulls
the newest build next to itself, and swaps it in on restart. Users never need
a new download link - the copy they already have keeps itself current.

Manifest (served from one stable URL, set in ``config.json`` as
``update.url`` or with ``CRBOT_UPDATE_URL``)::

    {
      "version": "1.6.1",
      "url": "https://example.com/ClashRoyaleBot.exe",
      "sha256": "<hex digest of the exe>",
      "notes": "what changed"
    }
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

from . import settings
from .paths import resource, writable_dir

TIMEOUT = 10
STATE = {
    "version": "",
    "latest": "",
    "notes": "",
    "state": "idle",     # idle | checking | ready | downloading | disabled | error
    "error": "",
    "staged": False,
    "configured": False,
    "updated": 0.0,
}
_LOCK = threading.Lock()
_WORKER: threading.Thread | None = None
_CHANGELOG: list[dict] | None = None


def changelog() -> list[dict]:
    """The bundled release history, newest first (survives with no network)."""
    global _CHANGELOG
    if _CHANGELOG is not None:
        return _CHANGELOG
    items: list[dict] = []
    try:
        data = json.loads(resource("changelog.json").read_text(encoding="utf-8"))
        releases = data.get("releases") if isinstance(data, dict) else data
        for entry in releases or []:
            if not isinstance(entry, dict) or not entry.get("version"):
                continue
            notes = entry.get("notes") or []
            if isinstance(notes, str):
                notes = [notes]
            items.append({
                "version": str(entry.get("version")),
                "date": str(entry.get("date") or ""),
                "notes": [str(n) for n in notes if str(n).strip()],
            })
    except (OSError, ValueError):
        items = []
    items.sort(key=lambda r: _parts(r["version"]), reverse=True)
    _CHANGELOG = items
    return items


def _merge_changelog(remote) -> list[dict]:
    """Merge a manifest's changelog over the bundled one, newest first."""
    merged = {item["version"]: item for item in changelog()}
    if isinstance(remote, list):
        for entry in remote:
            if not isinstance(entry, dict) or not entry.get("version"):
                continue
            notes = entry.get("notes") or []
            if isinstance(notes, str):
                notes = [notes]
            merged[str(entry["version"])] = {
                "version": str(entry["version"]),
                "date": str(entry.get("date") or ""),
                "notes": [str(n) for n in notes if str(n).strip()],
            }
    items = sorted(merged.values(), key=lambda r: _parts(r["version"]), reverse=True)
    global _CHANGELOG
    _CHANGELOG = items
    return items


def current_version() -> str:
    try:
        data = json.loads(resource("version.json").read_text(encoding="utf-8"))
        return str(data.get("version") or "0.0.0")
    except (OSError, ValueError):
        return "0.0.0"


def _parts(text: str) -> tuple[int, ...]:
    bits = []
    for chunk in str(text or "").replace("-", ".").split(".")[:4]:
        try:
            bits.append(int(chunk))
        except ValueError:
            bits.append(0)
    return tuple(bits) or (0,)


def _manifest_url() -> str:
    env = os.environ.get("CRBOT_UPDATE_URL", "").strip()
    if env:
        return env
    try:
        cfg = settings.load()
        return str(settings.get_value(cfg, "update.url", "") or "").strip()
    except Exception:  # noqa: BLE001
        return ""


def _pending() -> Path:
    return writable_dir() / "ClashRoyaleBot.new.exe"


def _frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _set(**kwargs) -> None:
    with _LOCK:
        STATE.update(kwargs)
        STATE["updated"] = time.time()


def status() -> dict:
    with _LOCK:
        if not STATE.get("version"):
            STATE["version"] = current_version()
        if not STATE.get("latest"):
            STATE["latest"] = STATE["version"]
        out = dict(STATE)
    out["changelog"] = changelog()
    return out


def _download(url: str, digest: str) -> bool:
    target = _pending()
    tmp = target.with_suffix(".part")
    try:
        with requests.get(url, stream=True, timeout=30) as response:
            response.raise_for_status()
            hasher = hashlib.sha256()
            with tmp.open("wb") as handle:
                for chunk in response.iter_content(1024 * 256):
                    if not chunk:
                        continue
                    handle.write(chunk)
                    hasher.update(chunk)
            if digest and hasher.hexdigest().lower() != digest.lower():
                tmp.unlink(missing_ok=True)
                _set(state="error", error="download failed the checksum")
                return False
            tmp.replace(target)
            return True
    except (OSError, requests.RequestException):
        tmp.unlink(missing_ok=True)
        _set(state="error", error="could not download the update")
        return False


def check(force: bool = False) -> dict:
    """Look for a newer build. Safe to call from any thread."""
    url = _manifest_url()
    STATE["version"] = current_version()
    _set(configured=bool(url))
    if not url:
        # No publishing link yet: the bundled change log is still the source
        # of truth, so the Updates card shows "up to date" instead of a scary
        # "not configured" with an empty Latest.
        _set(state="idle", latest=STATE["version"], notes="", error="")
        return status()
    if not force and time.time() - float(STATE.get("updated") or 0) < 60:
        return status()

    _set(state="checking", error="")
    try:
        response = requests.get(url, timeout=TIMEOUT)
        response.raise_for_status()
        manifest = response.json()
    except (requests.RequestException, ValueError):
        _set(state="error", error="could not read the update manifest")
        return status()
    if not isinstance(manifest, dict):
        _set(state="error", error="bad update manifest")
        return status()

    latest = str(manifest.get("version") or "").strip()
    notes = str(manifest.get("notes") or "")
    log = manifest.get("changelog")
    if latest and not (isinstance(log, list) and log):
        log = [{"version": latest, "date": "", "notes": [notes] if notes else []}]
    _merge_changelog(log)
    if not latest:
        bundled = changelog()
        latest = bundled[0]["version"] if bundled else ""
    _set(latest=latest, notes=notes)
    if not latest or _parts(latest) <= _parts(STATE["version"]):
        _set(state="ready" if _pending().is_file() else "idle", staged=_pending().is_file())
        return status()

    if not _frozen():
        _set(state="disabled", error="updates only apply to the packaged app")
        return status()

    download_url = str(manifest.get("url") or "").strip()
    if not download_url:
        _set(state="error", error="manifest has no download url")
        return status()

    _set(state="downloading", staged=False)
    if _download(download_url, str(manifest.get("sha256") or "")):
        _set(state="ready", staged=True, error="")
    return status()


def start_background() -> None:
    """Check once shortly after launch, then every six hours."""
    global _WORKER
    if _WORKER is not None or not _manifest_url():
        return

    def run() -> None:
        time.sleep(4)
        while True:
            try:
                check(force=True)
            except Exception:  # noqa: BLE001
                pass
            time.sleep(6 * 3600)

    _WORKER = threading.Thread(target=run, name="updater", daemon=True)
    _WORKER.start()


def apply_and_restart() -> bool:
    """Swap the staged exe in and relaunch, then quit this process."""
    pending = _pending()
    if not _frozen() or not pending.is_file():
        return False
    exe = Path(sys.executable).resolve()
    script = writable_dir() / "apply_update.bat"
    try:
        script.write_text(
            "@echo off\r\n"
            "timeout /t 1 /nobreak >nul\r\n"
            ":wait\r\n"
            f'tasklist /fi "PID eq {os.getpid()}" 2>nul | find "{os.getpid()}" >nul\r\n'
            "if not errorlevel 1 (timeout /t 1 /nobreak >nul & goto wait)\r\n"
            f'move /y "{exe.name}" "{exe.stem}.old.exe" >nul\r\n'
            f'move /y "{pending.name}" "{exe.name}" >nul\r\n'
            f'start "" "{exe.name}"\r\n'
            f'del "{exe.stem}.old.exe" >nul 2>nul\r\n'
            'del "%~f0" >nul 2>nul\r\n',
            encoding="utf-8",
        )
    except OSError:
        return False
    flags = 0
    if os.name == "nt":
        flags = (
            getattr(subprocess, "DETACHED_PROCESS", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
            | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        )
    try:
        subprocess.Popen(["cmd", "/c", str(script)], cwd=str(writable_dir()),
                         creationflags=flags, close_fds=True)
    except OSError:
        return False

    def quit_soon() -> None:
        time.sleep(0.8)
        os._exit(0)

    threading.Thread(target=quit_soon, daemon=True).start()
    return True

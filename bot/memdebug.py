"""Built-in memory debugger/dumper.

While a match is live this records everything the reader proves, so offsets and
game data can be collected just by playing instead of running one-off scripts:

  * build identity: pid, libg base/end, Android/game version, ABI
  * the vtable offsets and heap-region bounds currently in use
  * both KingTowers: gid, team, elixir, hand/queue sizes, revealed cards
  * every character: gid, team, card, tile position, HP/max

Records go to ``writable_dir()/memdebug/`` as JSONL (one object per line) plus
a ``latest.json`` summary, so a match can be replayed offline. The writer runs
on its own thread and every public method swallows its own errors: the frame
loop must never stop because a debug write failed.

Nothing here writes to the game. It only records values already read through
``/proc/<pid>/mem``.
"""
from __future__ import annotations

import json
import re
import subprocess
import threading
import time
from collections import deque
from pathlib import Path

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
MAX_FILES = 24
SAMPLE_EVERY = 1.0


class MemoryDebugger:
    """Collect memory-read facts into rotating JSONL files."""

    def __init__(
        self,
        directory: Path,
        adb: str = "",
        device: str = "",
        package: str = "com.supercell.clashroyale",
        enabled: bool = True,
    ) -> None:
        self.directory = Path(directory)
        self.adb = adb
        self.device = device
        self.package = package
        self.enabled = enabled
        self.path: Path | None = None
        self.error = ""
        self._lock = threading.Lock()
        self._queue: deque[dict] = deque()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._last: dict[str, float] = {}
        self._counters: dict[str, int] = {}
        self._meta: dict = {}
        self._offset_info: dict = {}
        self._regions: dict = {}
        self._started_at = 0.0

    # -- lifecycle ------------------------------------------------------

    def start(self, meta: dict | None = None) -> None:
        if not self.enabled or self._thread is not None:
            return
        self._started_at = time.time()
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            self.error = str(exc)
            self.enabled = False
            return
        self._meta = dict(meta or {})
        self._meta.update(self._build_identity())
        stamp = time.strftime("%Y%m%d-%H%M%S")
        pid = self._meta.get("pid") or "0"
        self.path = self.directory / f"memdebug-{stamp}-{pid}.jsonl"
        self._prune()
        self.event("meta", **self._meta)
        self._stop.clear()
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        thread = self._thread
        if thread is None:
            return
        self._stop.set()
        thread.join(timeout=2.0)
        self._thread = None
        self._write_summary()
        self.event("stopped", seconds=round(time.time() - self._started_at, 1))

    def _prune(self) -> None:
        try:
            files = sorted(self.directory.glob("memdebug-*.jsonl"),
                           key=lambda p: p.stat().st_mtime)
        except OSError:
            return
        for old in files[:-MAX_FILES]:
            try:
                old.unlink()
            except OSError:
                pass

    # -- recording ------------------------------------------------------

    def event(self, kind: str, **fields) -> None:
        if not self.enabled:
            return
        record = {"t": round(time.time(), 3), "kind": kind}
        record.update(fields)
        with self._lock:
            self._queue.append(record)
            self._counters[kind] = self._counters.get(kind, 0) + 1
            if kind in ("meta", "offsets", "regions", "stopped"):
                self._last[kind] = record["t"]
                if kind == "offsets":
                    self._offset_info = fields
                elif kind == "regions":
                    self._regions.update(fields)

    def throttled(self, kind: str, every: float = SAMPLE_EVERY, **fields) -> bool:
        """Record only if this kind's last sample is older than ``every``."""
        now = time.monotonic()
        with self._lock:
            last = self._last.get("mono:" + kind, 0.0)
            if now - last < every:
                return False
            self._last["mono:" + kind] = now
        self.event(kind, **fields)
        return True

    def offsets(self, derived, module_base: int, module_end: int) -> None:
        self.event(
            "offsets",
            libg_base=module_base,
            libg_end=module_end,
            vptr_king_off=getattr(derived, "vptr_king_off", 0),
            vptr_char_off=getattr(derived, "vptr_char_off", 0),
            vptr_hp_off=getattr(derived, "vptr_hp_off", 0),
            char=dict(getattr(derived, "char", {}) or {}),
            king=dict(getattr(derived, "king", {}) or {}),
            hp=dict(getattr(derived, "hp", {}) or {}),
        )

    def regions(self, **fields) -> None:
        self.event("regions", **fields)

    def kings(self, states: list[dict], chosen: dict | None = None) -> None:
        self.throttled(
            "kings",
            states=[
                {
                    "base": s.get("base"),
                    "gid": s.get("gid"),
                    "team": s.get("team"),
                    "x": s.get("x"),
                    "y": s.get("y"),
                    "elixir": s.get("elixir"),
                    "played": s.get("played"),
                    "hand_size": s.get("hand_size"),
                    "queue_size": s.get("queue_size"),
                }
                for s in states
            ],
            chosen=(
                {"gid": chosen.get("gid"),
                 "elixir": chosen.get("elixir")} if chosen else None
            ),
        )

    def units(self, units: list[dict]) -> None:
        self.throttled("units", units=[
            {
                "team": u.get("team"),
                "card": u.get("card"),
                "name": u.get("unit"),
                "x": u.get("x"),
                "y": u.get("y"),
                "hp": u.get("hp"),
                "hp_max": u.get("hp_max"),
            }
            for u in units
        ])

    def towers(self, towers: list[dict]) -> None:
        self.throttled("towers", towers=[
            {
                "name": t.get("name"),
                "team": t.get("team"),
                "x": t.get("x"),
                "y": t.get("y"),
                "hp": t.get("hp"),
                "hp_max": t.get("hp_max"),
                "data_id": t.get("data_id"),
                "gid": t.get("gid"),
            }
            for t in towers
        ])

    def match(self, key: str, **fields) -> None:
        self.throttled("match", every=2.0, key=key, **fields)

    # -- status ---------------------------------------------------------

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "path": str(self.path) if self.path else "",
                "counters": dict(self._counters),
                "meta": dict(self._meta),
                "offsets": dict(self._offset_info),
                "regions": dict(self._regions),
                "seconds": round(time.time() - self._started_at, 1)
                if self._started_at else 0.0,
            }

    # -- internals ------------------------------------------------------

    def _build_identity(self) -> dict:
        if not self.adb or not self.device:
            return {}
        out: dict = {}
        for name, args in (
            ("android", ("getprop", "ro.build.version.release")),
            ("abi", ("getprop", "ro.product.cpu.abi")),
        ):
            try:
                proc = subprocess.run(
                    [self.adb, "-s", self.device, "shell", *args],
                    capture_output=True, timeout=10,
                    creationflags=_NO_WINDOW,
                )
                out[name] = proc.stdout.decode("ascii", "ignore").strip()
            except (OSError, subprocess.SubprocessError):
                pass
        try:
            proc = subprocess.run(
                [self.adb, "-s", self.device, "shell", "dumpsys", "package",
                 self.package],
                capture_output=True, timeout=15, creationflags=_NO_WINDOW,
            )
            text = proc.stdout.decode("ascii", "ignore")
            vn = re.search(r"versionName=(\S+)", text)
            vc = re.search(r"versionCode=(\d+)", text)
            if vn:
                out["version"] = vn.group(1)
            if vc:
                out["version_code"] = int(vc.group(1))
        except (OSError, subprocess.SubprocessError):
            pass
        return out

    def _writer(self) -> None:
        while not self._stop.is_set() or self._queue:
            batch: list[dict] = []
            with self._lock:
                while self._queue:
                    batch.append(self._queue.popleft())
            if batch and self.path is not None:
                try:
                    with self.path.open("a", encoding="utf-8") as handle:
                        for record in batch:
                            handle.write(json.dumps(record, separators=(",", ":")))
                            handle.write("\n")
                    self._write_latest()
                except OSError as exc:
                    self.error = str(exc)
            self._stop.wait(0.5)

    def _write_latest(self) -> None:
        if self.path is None:
            return
        try:
            (self.directory / "latest.json").write_text(
                json.dumps(self.snapshot(), indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    def _write_summary(self) -> None:
        if self.path is None:
            return
        try:
            data = self.snapshot()
            summary = self.path.with_suffix(".summary.json")
            summary.write_text(json.dumps(data, indent=2), encoding="utf-8")
            self._write_latest()
        except OSError:
            pass

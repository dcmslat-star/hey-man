"""Live game memory over adb root, with pixel vision as the fallback.

The first version of this bot was pixels-only. The offsets in this module come
from a public MIT memory-offset sheet (see ``docs/MEMORY.md``); they are
version-locked, so nothing here is trusted until it passes the validation
checklist at the bottom of that sheet. When the game updates, the anchor scan
below re-derives every field it can and caches the result per game version.

Nothing is injected: this is a read of ``/proc/<pid>/mem`` through the
emulator's own root adb, exactly like any debugger. If root or the offsets are
not available, :class:`MemoryReader` reports ``available == False`` and the
reader keeps using the tile model.
"""
from __future__ import annotations

import json
import struct
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .paths import writable_dir
from .memdebug import MemoryDebugger

_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
PAGE = 4096
# Read a whole region in chunks this size. 4 MB keeps one adb round trip short
# enough to stay responsive while still amortising the process spawn.
CHUNK = 1024 * PAGE
# Coordinates are stored as 1000 units per tile.
UNITS_PER_TILE = 1000.0
ARENA_W = 18000
ARENA_H = 32000

# A stable princess-tower coordinate pair, in raw memory space. The sheet lists
# (3500, 6500) and (14500, 6500); a match in the other orientation stores the
# rotated pair, so all four are anchors.
PRINCESS_ANCHORS = (
    (3500, 6500),
    (14500, 6500),
    (14500, 25500),
    (3500, 25500),
)
KING_ANCHORS = (
    (9000, 1500),
    (9000, 30500),
)
INSTANCE_MIN, INSTANCE_MAX = 4_900_000, 5_100_000

# --- offsets proven live on build 17.456.261206 (x86_64), 2026-12-01.
#
# Re-derived from a full heap dump, not taken from an old sheet. The two
# KingTowers (instance GID 5,000,000 and 5,000,003) both start with the same
# vtable, which lives at libg.so + 0x1CACE08 in this build. Field offsets below
# are relative to that object base.
#
# Verified:
#   - gid/team/x/y/z at the classic offsets (x/y are 0 for towers: their world
#     position is on a transform component, so side must come from the queue).
#   - hand / next-card queue are vectors of *deck indices* at +0x268 / +0x278.
#   - the local king is the one whose queue size is 4.
#   - elixir is a raw i32 at +0x360 (value/10000, 0..100000 = 0..10.0 elixir).
#   - +0x2E0 is the cards that player has *played*, in order, -1 padded. The
#     client never receives the opponent's full deck, so this is the exact
#     revealed deck: it grows as the opponent drops cards.
KING_VPTR_OFF = 0x1CACE08
HP_VPTR_OFF = 0x1CB31F8
# Every non-king character (troops, buildings, princess towers) shares this
# vtable on build 17.456.261206; kings have KING_VPTR_OFF.
CHAR_VPTR_OFF = 0x1CAC170

CHAR_OFFSETS = {
    "vptr": 0x00,
    "gid": 0x08,
    "manager": 0x10,
    "data": 0x48,
    # +0x78 is NOT the team on build 17.456.261206 (always 0). The real side
    # is +0x9C, and the world position is +0xA0/+0xA4 (not +0x7C/+0x80, which
    # read 0 for every character). +0xAC duplicates the y coordinate and is
    # not a card id; the card GID is +0xD0.
    "team": 0x9C,
    "x": 0xA0,
    "y": 0xA4,
    "z": 0x8C,
    "card": 0xD0,
    "level": 0x120,
    "timer": 0x128,
}
KING_OFFSETS = {
    "hand_ptr": 0x268,
    "hand_cap": 0x270,
    "hand_size": 0x274,
    "queue_ptr": 0x278,
    "queue_cap": 0x280,
    "queue_size": 0x284,
    "played": 0x2E0,
    "levels": 0x300,
    "elixir": 0x360,
}
HP_OFFSETS = {
    "vptr": 0x00,
    "parent": 0x08,
    "hp": 0x10,
    "max": 0x14,
    "shield": 0x18,
}

CARD_GID_MIN, CARD_GID_MAX = 26_000_000, 29_500_000

# --- stable battle chain (build 17.456.261206, x86_64) -----------------
# These are relative to libg.so / the objects they point at, not absolute
# addresses. They are the same chain the game's own reader uses:
#
#   manager = *(libg + 0x1DE1C78)
#   state   = *(manager + 0x28)
#   mode    = *(state + 0x90)
#   gom     = *(mode + 0x40)       game object manager
#   battle  = *(mode + 0xA8)       battle/player object
#   kings   = *(battle + 0xE0), *(battle + 0xE8)
#
# The GOM is the authoritative object list: it contains every character,
# tower, area effect and projectile in the match. Reading it is far cheaper
# and more complete than scanning heap regions.
MANAGER_RVA = 0x1DE1C78
MGR_STATE = 0x28
STATE_MODE = 0x90
MODE_GOM = 0x40
MODE_BATTLE = 0xA8
BATTLE_PLAYERS = (0xE0, 0xE8)
GOM_OBJECTS = 0x08
GOM_CAPACITY = 0x10
GOM_COUNT = 0x14
CHAR_COMPONENTS = 0x18
CHAR_COMPONENT_COUNT = 0x24

# Tower characters have no card GID. Their LogicData row is the reliable type
# marker: 35,000,000 is a KingTower and 35,000,001 a PrincessTower on this
# build. The GIDs are stable in practice, but the data id is what the client
# itself uses, so it is the primary test.
TOWER_DATA_KING = 35_000_000
TOWER_DATA_PRINCESS = 35_000_001
TOWER_CARD = 0xFFFFFFFF
TOWER_GIDS = frozenset({5_000_000, 5_000_001, 5_000_002, 5_000_003,
                        5_000_004, 5_000_005})


def tower_name(team: int, x: int | None, data_id: int | None = None,
               gid: int | None = None, y: int | None = None) -> str | None:
    """Map a tower character to the ESP/policy tower key.

    The side comes from the arena position when it is known: the client always
    draws the local player at the bottom, which is the larger raw y. The
    ``team`` field is the fallback (1 = local/blue on this build). x alone is
    enough to tell the two princess lanes apart. The data id is checked first
    because the instance GIDs are only a fallback.
    """
    if y is not None and 0 < int(y) <= ARENA_H:
        ally = int(y) > ARENA_H // 2
    else:
        ally = int(team) == 1
    if data_id == TOWER_DATA_KING or gid in (5_000_000, 5_000_003):
        return "ally_king" if ally else "enemy_king"
    if data_id == TOWER_DATA_PRINCESS or gid in (5_000_001, 5_000_002,
                                                 5_000_004, 5_000_005):
        lane = "left" if int(x or 0) < ARENA_W // 2 else "right"
        side = "ally" if ally else "enemy"
        return f"{lane}_{side}_princess"
    return None


def _load_card_names() -> dict[int, str]:
    """card-id -> name, from the bundled table. Best effort."""
    try:
        body = json.loads(
            (Path(__file__).resolve().parent.parent / "data" / "card_ids.json")
            .read_text(encoding="utf-8")
        )
        return {int(gid): str(name) for gid, name in body.get("by_gid", {}).items()}
    except (OSError, ValueError, TypeError):
        return {}


CARD_NAMES = _load_card_names()


def _load_card_units() -> dict[str, str]:
    """card name -> the model's unit id for that card, from card_summons.

    A spawner card (skeletons, goblin_gang) summons several unit ids; the one
    with the largest spawn count is the card's main body, which is the label
    the ESP should show. Cards absent from the table fall back to their name.
    """
    try:
        body = json.loads(
            (Path(__file__).resolve().parent.parent / "data" / "card_summons.json")
            .read_text(encoding="utf-8")
        )
        cards = body.get("cards", {})
        out: dict[str, str] = {}
        for card, units in cards.items():
            if isinstance(units, dict) and units:
                out[str(card)] = str(
                    max(units.items(), key=lambda kv: int(kv[1]))[0]
                )
        return out
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


CARD_UNITS = _load_card_units()


def _load_card_costs() -> dict[str, int]:
    try:
        body = json.loads(
            (Path(__file__).resolve().parent.parent / "data" / "cards.json")
            .read_text(encoding="utf-8")
        )
        cards = body.get("cards", {})
        return {name: int(info.get("cost", 0)) for name, info in cards.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}


CARD_COSTS = _load_card_costs()


def _u32(data: bytes, off: int) -> int | None:
    if off < 0 or off + 4 > len(data):
        return None
    return struct.unpack_from("<I", data, off)[0]


def _i32(data: bytes, off: int) -> int | None:
    if off < 0 or off + 4 > len(data):
        return None
    return struct.unpack_from("<i", data, off)[0]


def _u64(data: bytes, off: int) -> int | None:
    if off < 0 or off + 8 > len(data):
        return None
    return struct.unpack_from("<Q", data, off)[0]


@dataclass
class Region:
    start: int
    end: int
    perms: str
    path: str

    @property
    def size(self) -> int:
        return self.end - self.start

    def scannable(self) -> bool:
        """Whether a native object heap may live here.

        Java heaps, JIT caches, stacks and graphics buffers are skipped: the
        engine objects are normal native allocations, and scanning the 2 GB
        Dalvik linear alloc just burns adb bandwidth.
        """
        if "r" not in self.perms or "w" not in self.perms:
            return False
        if self.path.startswith("/dev/"):
            return False
        for skip in (
            "dalvik", "jit-cache", "[stack]", "[vsyscall]", "[vvar]",
            "gralloc", "ashmem",
        ):
            if skip in self.path:
                return False
        return True


@dataclass
class TowerHit:
    coord_addr: int     # address of the x dword found by the scan
    x: int
    y: int


@dataclass
class Derived:
    """Offsets proven against a live match, cached per game version."""

    version: str = ""
    char: dict = field(default_factory=lambda: dict(CHAR_OFFSETS))
    king: dict = field(default_factory=lambda: dict(KING_OFFSETS))
    hp: dict = field(default_factory=lambda: dict(HP_OFFSETS))
    princess_coords: tuple = ()
    king_coords: tuple = ()
    scan_ms: int = 0
    validated: bool = False
    # Vtable addresses stored as offsets from the libg.so base, so they survive
    # ASLR and a relaunch of the same build.
    vptr_char_off: int = 0
    vptr_king_off: int = 0
    vptr_hp_off: int = 0
    # The heap region that held the kings last time. Every live match in this
    # build allocated both KingTowers inside one ~6.8 MB scudo region, so
    # rescanning just that region finds them in about a second instead of 40.
    king_region_start: int = 0
    king_region_end: int = 0
    # The heap region that held the HitpointComponents last match. Unit HP and
    # the parent character pointer live there, so a cached region makes a unit
    # sweep cheap.
    hp_region_start: int = 0
    hp_region_end: int = 0
    # ...and the region that holds the character objects themselves.
    char_region_start: int = 0
    char_region_end: int = 0

    def to_json(self) -> dict:
        return {
            "version": self.version,
            "char": self.char,
            "king": self.king,
            "hp": self.hp,
            "princess_coords": list(self.princess_coords),
            "king_coords": list(self.king_coords),
            "scan_ms": self.scan_ms,
            "validated": self.validated,
            "vptr_char_off": self.vptr_char_off,
            "vptr_king_off": self.vptr_king_off,
            "vptr_hp_off": self.vptr_hp_off,
            "king_region_start": self.king_region_start,
            "king_region_end": self.king_region_end,
            "hp_region_start": self.hp_region_start,
            "hp_region_end": self.hp_region_end,
            "char_region_start": self.char_region_start,
            "char_region_end": self.char_region_end,
        }

    @classmethod
    def from_json(cls, body: dict) -> "Derived":
        out = cls()
        out.version = str(body.get("version") or "")
        for name in ("char", "king", "hp"):
            saved = body.get(name)
            if isinstance(saved, dict):
                merged = getattr(out, name)
                merged.update({k: int(v) for k, v in saved.items()
                               if isinstance(v, int)})
        pc = body.get("princess_coords") or ()
        if isinstance(pc, (list, tuple)) and len(pc) == 2:
            out.princess_coords = (int(pc[0]), int(pc[1]))
        kc = body.get("king_coords") or ()
        if isinstance(kc, (list, tuple)) and len(kc) == 2:
            out.king_coords = (int(kc[0]), int(kc[1]))
        out.scan_ms = int(body.get("scan_ms") or 0)
        out.validated = bool(body.get("validated"))
        out.vptr_char_off = int(body.get("vptr_char_off") or 0)
        out.vptr_king_off = int(body.get("vptr_king_off") or 0)
        out.vptr_hp_off = int(body.get("vptr_hp_off") or 0)
        out.king_region_start = int(body.get("king_region_start") or 0)
        out.king_region_end = int(body.get("king_region_end") or 0)
        out.hp_region_start = int(body.get("hp_region_start") or 0)
        out.hp_region_end = int(body.get("hp_region_end") or 0)
        out.char_region_start = int(body.get("char_region_start") or 0)
        out.char_region_end = int(body.get("char_region_end") or 0)
        return out


class AdbMemory:
    """Attach to the game and read its address space through adb."""

    def __init__(self, adb: str, device: str, package: str = "com.supercell.clashroyale") -> None:
        self.adb = adb
        self.device = device
        self.package = package
        self.pid: int | None = None
        self.maps: list[Region] = []
        self.module_base: int | None = None
        self.module_end: int | None = None
        self.error: str = ""

    def _run(self, *args: str, timeout: float = 20.0) -> subprocess.CompletedProcess:
        return subprocess.run(
            [self.adb, "-s", self.device, *args],
            capture_output=True,
            timeout=timeout,
            creationflags=_NO_WINDOW,
        )

    def attach(self) -> bool:
        try:
            proc = self._run("shell", f"pidof {self.package}")
            pid_text = proc.stdout.decode("ascii", "ignore").strip()
            self.pid = int(pid_text.split()[0]) if pid_text else None
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.error = f"pidof: {exc}"
            self.pid = None
        if not self.pid:
            self.error = "Clash Royale is not running"
            return False
        try:
            maps = self._run("shell", f"cat /proc/{self.pid}/maps")
        except subprocess.SubprocessError as exc:
            self.error = f"maps: {exc}"
            return False
        if maps.returncode != 0:
            self.error = "cannot read /proc maps (root needed: adb root)"
            return False
        self.maps = self._parse_maps(maps.stdout.decode("utf-8", "ignore"))
        self._find_module("libg.so")
        if self.module_base is None:
            self.error = "libg.so is not mapped"
            return False
        return True

    @staticmethod
    def _parse_maps(text: str) -> list[Region]:
        out: list[Region] = []
        for line in text.splitlines():
            parts = line.split(maxsplit=5)
            if len(parts) < 5:
                continue
            try:
                lo, hi = parts[0].split("-")
                start, end = int(lo, 16), int(hi, 16)
            except ValueError:
                continue
            path = parts[5] if len(parts) >= 6 else ""
            out.append(Region(start, end, parts[1], path))
        return out

    def _find_module(self, name: str) -> None:
        bases = [r for r in self.maps if r.path.endswith("/" + name) and "x" in r.perms]
        if not bases:
            bases = [r for r in self.maps if r.path.endswith("/" + name)]
        if not bases:
            return
        mod = sorted(bases, key=lambda r: r.start)
        self.module_base = mod[0].start
        self.module_end = max(r.end for r in self.maps if r.path.endswith("/" + name))

    def in_module(self, addr: int) -> bool:
        if self.module_base is None or self.module_end is None:
            return False
        return self.module_base <= addr < self.module_end

    def in_mapped(self, addr: int) -> bool:
        """Whether a guest address falls in any readable mapping we have."""
        for region in self.maps:
            if region.start <= addr < region.end:
                return True
        return False

    def read(self, addr: int, size: int) -> bytes:
        """Read raw bytes. ``addr`` need not be page aligned."""
        if self.pid is None:
            return b""
        first = addr // PAGE
        last = (addr + size - 1) // PAGE
        pages = last - first + 1
        proc = self._run(
            "exec-out",
            f"dd if=/proc/{self.pid}/mem bs={PAGE} skip={first} count={pages}",
            timeout=20.0,
        )
        if proc.returncode != 0 or not proc.stdout:
            return b""
        return proc.stdout[addr - first * PAGE:][:size]

    def read_region(self, region: Region, chunk: int = CHUNK) -> bytes:
        if self.pid is None:
            return b""
        first = region.start // PAGE
        pages = (region.size + PAGE - 1) // PAGE
        out = bytearray()
        done = 0
        while done < pages:
            n = min(chunk // PAGE, pages - done)
            proc = self._run(
                "exec-out",
                f"dd if=/proc/{self.pid}/mem bs={PAGE} skip={first + done} count={n}",
                timeout=60.0,
            )
            if proc.returncode != 0 or not proc.stdout:
                break
            out.extend(proc.stdout)
            if len(proc.stdout) < n * PAGE:
                break
            done += n
        return bytes(out)


class MemoryReader:
    """Turn a live match into the same fields the tile model produces."""

    CACHE = "memory_offsets_v2.json"

    def __init__(
        self,
        adb: str,
        device: str,
        log=None,
        debug: bool = False,
        debug_dir: Path | str | None = None,
    ) -> None:
        self.mem = AdbMemory(adb, device)
        self.log = log or (lambda _msg: None)
        self.debug = MemoryDebugger(
            Path(debug_dir) if debug_dir else writable_dir() / "memdebug",
            adb=adb,
            device=device,
            enabled=debug,
        )
        self.version = ""
        self.derived = Derived()
        # The vtable offsets below are proven on build 17.456.261206. A future
        # build either finds them empty (discovery then falls back to the GID
        # signature and re-derives), or overrides them with what it finds.
        self.derived.vptr_king_off = KING_VPTR_OFF
        self.derived.vptr_hp_off = HP_VPTR_OFF
        self.derived.vptr_char_off = CHAR_VPTR_OFF
        self.available = False
        self.last_error = ""
        self._last_attach = 0.0
        self._attach_every = 5.0
        self._scan_lock = threading.Lock()
        self._discovering = False
        self._last_scan = 0.0
        self._kings: list[dict] = []
        self._kings_pid: int | None = None
        self._opp_played: list[int] = []
        self._opp_plays: list[dict] = []
        self._last_hand_read = 0.0
        self._match_clock = 0.0
        # Live unit ESP: a background sweep of the HitpointComponent region.
        # The frame loop must never block on it, so it runs on its own thread
        # and poll_units() just returns the latest snapshot.
        self._unit_run = False
        self._unit_thread: threading.Thread | None = None
        self._units_started_at = 0.0
        self._unit_lock = threading.Lock()
        self._units: list[dict] = []
        self._towers: list[dict] = []
        self._units_at = 0.0
        # char base -> (hp, max), rebuilt by an HP-region sweep every few s
        self._hp_by_char: dict[int, tuple[int, int]] = {}
        self._non_unit_chars: set[int] = set()
        self._hp_full_at = 0.0
        # Both kings are characters with an HP component, so the unit sweep
        # sees them too. Recording their bases here means king discovery does
        # not have to scan the heap: the two regions are not stable per match.
        self._king_hints: dict[int, int] = {}
        self._unit_base: int | None = None

    # -- lifecycle ------------------------------------------------------

    def connect(self, version: str = "") -> bool:
        self.version = version or self.version
        if not self.mem.attach():
            self.available = False
            self.last_error = self.mem.error
            return False
        self.available = True
        self.last_error = ""
        self._last_attach = time.monotonic()
        self.debug.start(meta={
            "pid": self.mem.pid,
            "libg_base": self.mem.module_base,
            "libg_end": self.mem.module_end,
            "build": self.version,
        })
        self.debug.offsets(self.derived, self.mem.module_base or 0,
                           self.mem.module_end or 0)
        if self.mem.pid != self._kings_pid:
            self._kings_pid = self.mem.pid
            with self._scan_lock:
                self._kings = []
                self._discovering = False
                self._last_scan = 0.0
            self._opp_played = []
            self._opp_plays = []
            self._match_clock = 0.0
            self._units = []
            self._towers = []
            self._hp_by_char = {}
            self._non_unit_chars = set()
            self._king_hints = {}
            self._hp_full_at = 0.0
        cached = self._load_cache()
        if cached and cached.version == self.version:
            self.derived = cached
            # A junk fallback hit once poisoned the king vtable offset. Only
            # accept a cached offset that points inside libg.so; otherwise use
            # the offset proven for this build.
            size = (self.mem.module_end or 0) - (self.mem.module_base or 0)
            for name, default in (
                ("vptr_king_off", KING_VPTR_OFF),
                ("vptr_char_off", CHAR_VPTR_OFF),
                ("vptr_hp_off", HP_VPTR_OFF),
            ):
                off = int(getattr(self.derived, name) or 0)
                if not (0 < off < size):
                    setattr(self.derived, name, default)
            self.save_cache()
            self.log(f"memory offsets restored for {self.version}")
        return True

    def ensure_attached(self) -> bool:
        now = time.monotonic()
        if self.available and now - self._last_attach < self._attach_every:
            return True
        # The pid changes when the game restarts; the module base moves on every
        # launch. Re-attach cheaply.
        if not self.available or self.mem.pid is None or now - self._last_attach >= self._attach_every:
            return self.connect(self.version)
        return True

    # -- cache ----------------------------------------------------------

    def _cache_path(self) -> Path:
        return writable_dir() / self.CACHE

    def _load_cache(self) -> Derived | None:
        try:
            body = json.loads(self._cache_path().read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        try:
            return Derived.from_json(body)
        except (TypeError, ValueError):
            return None

    def save_cache(self) -> None:
        try:
            self._cache_path().write_text(
                json.dumps(self.derived.to_json(), indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    # -- anchor scan ----------------------------------------------------

    def scan_anchors(self, log=None) -> list[TowerHit]:
        """Find every adjacent (x, y) dword pair matching a princess anchor.

        The coordinates are engine facts and do not move between builds; only
        the field *offsets* inside the struct do. A hit gives both.
        """
        note = log or (lambda _m: None)
        hits: list[TowerHit] = []
        patterns = [struct.pack("<ii", x, y) for x, y in PRINCESS_ANCHORS]
        offsets = self.mem.maps
        started = time.monotonic()
        scanned = 0
        for region in offsets:
            if not region.scannable():
                continue
            # Anything bigger than 64 MB is a linear allocation space, not an
            # object heap; the engine's characters live in small pages.
            if region.size > 64 * 1024 * 1024:
                continue
            data = self.mem.read_region(region)
            if not data:
                continue
            scanned += len(data)
            for pat in patterns:
                start = 0
                while True:
                    i = data.find(pat, start)
                    if i < 0:
                        break
                    hits.append(TowerHit(region.start + i, struct.unpack_from("<i", pat)[0], struct.unpack_from("<i", pat, 4)[0]))
                    start = i + 1
            if time.monotonic() - started > 45.0:
                note("anchor scan hit its 45 s budget; using what was found")
                break
        elapsed = int((time.monotonic() - started) * 1000)
        note(f"scanned {scanned / 1048576:.1f} MB, {len(hits)} tower anchor hits in {elapsed} ms")
        return hits

    def derive(self, log=None) -> Derived:
        """Locate the struct base and re-derive the volatile offsets.

        v16's sheet places x at +0x7C and y at +0x80. That may have moved in
        v17, so the base is found by walking backwards from the coordinate
        pair looking for a pointer into libg followed by an instance GID in the
        tower range.
        """
        note = log or (lambda _m: None)
        hits = self.scan_anchors(note)
        out = Derived(version=self.version)
        out.scan_ms = 0
        if not hits:
            note("no princess anchor found")
            self.derived = out
            return out
        # Identify the struct base for the first hit by validating vptr+gid.
        for hit in hits:
            base, char = self._locate_base(hit.coord_addr)
            if base is None:
                continue
            out.char = char
            out.princess_coords = (hit.x, hit.y)
            note(
                f"princess tower base 0x{base:x} coord_off 0x{hit.coord_addr - base:x} "
                f"vptr_off 0x{char['vptr']:x} gid_off 0x{char['gid']:x}"
            )
            # Team and z are neighbours of x/y; read them using the found base.
            team = self._read_i32(base + out.char["team"])
            z = self._read_i32(base + out.char["z"])
            gid = self._read_u32(base + out.char["gid"])
            note(f"tower gid={gid} team={team} z={z}")
            if team not in (0, 1):
                note("team field not 0/1 at the sheet offset; scanning for it")
                team_off = self._find_team_offset(base)
                if team_off is not None:
                    out.char["team"] = team_off
            hp_off = self._find_hp(base, out.char)
            if hp_off is not None:
                out.hp = hp_off
                note(f"hitpoint component at +0x{hp_off['parent']:x} (parent backpointer)")
            king = self._find_king(out.char)
            if king is not None:
                out.king = king["offsets"]
                out.king_coords = king["coords"]
                note(f"king tower at {king['coords']} elixir_off=0x{out.king['elixir']:x} deck_off=0x{out.king['deck']:x}")
            out.validated = True
            self.derived = out
            self.save_cache()
            return out
        note("anchor hits had no valid LogicCharacter base")
        self.derived = out
        return out

    def _locate_base(self, coord_addr: int) -> tuple[int | None, dict]:
        """Find the struct start in front of a coordinate pair."""
        char = dict(CHAR_OFFSETS)
        # The normal case: the sheet offsets still hold.
        base = coord_addr - CHAR_OFFSETS["x"]
        if self._valid_character(base):
            return base, char
        # Otherwise walk back and look for a vptr+gid pair. Keep the distance
        # so the coordinate field offsets can be updated.
        for back in range(0x40, 0x200, 4):
            candidate = coord_addr - back
            if self._valid_character(candidate):
                char["x"] = back
                char["y"] = back + 4
                char["vptr"] = 0
                char["gid"] = 8
                return candidate, char
        return None, char

    def _valid_character(self, base: int) -> bool:
        head = self.mem.read(base, 0x30)
        if len(head) < 0x10:
            return False
        vptr = _u64(head, 0)
        gid = _u32(head, 8)
        if vptr is None or gid is None:
            return False
        if not self.mem.in_module(vptr):
            return False
        return INSTANCE_MIN <= gid <= INSTANCE_MAX

    def _find_team_offset(self, base: int) -> int | None:
        data = self.mem.read(base, 0x100)
        for off in range(0x40, 0x100, 4):
            value = _i32(data, off)
            if value in (0, 1):
                return off
        return None

    def _find_hp(self, base: int, char: dict) -> dict | None:
        """Walk +0x88..+0x140 for a component whose parent is ``base``."""
        window = self.mem.read(base + 0x88, 0x140 - 0x88)
        for off in range(0, len(window) - 8, 8):
            ptr = _u64(window, off)
            if not ptr or not self.mem.in_module(ptr):
                continue
            comp = self.mem.read(ptr, 0x20)
            if len(comp) < 0x18:
                continue
            if _u64(comp, 8) != base:
                continue
            hp = _i32(comp, 0x10)
            mx = _i32(comp, 0x14)
            if hp is None or mx is None or not (1 <= mx <= 24999) or not (0 <= hp <= mx):
                continue
            out = dict(HP_OFFSETS)
            out["parent"] = 8
            out["hp"] = 0x10
            out["max"] = 0x14
            return out
        return None

    def _find_king(self, char: dict) -> dict | None:
        """Locate the king tower (coords 9000,1500) and its extension fields."""
        for ax, ay in KING_ANCHORS:
            pat = struct.pack("<ii", ax, ay)
            for region in self.mem.maps:
                if not region.scannable() or region.size > 64 * 1024 * 1024:
                    continue
                # Avoid rescanning huge areas for the king: it shares the heap
                # with the princess we just found, so read a focused window.
                data = self.mem.read_region(region)
                index = data.find(pat)
                while index >= 0:
                    coord_addr = region.start + index
                    base = coord_addr - char["x"]
                    head = self.mem.read(base, max(0x300, base and 0x300))
                    if len(head) >= 0x20 and self._valid_character(base):
                        # King extension offsets may have drifted. Look for
                        # the 8-card GID array and the elixir value.
                        king = dict(KING_OFFSETS)
                        deck = self._find_deck(head)
                        if deck is not None:
                            king["deck"] = deck
                        elixir = self._find_elixir(head)
                        if elixir is not None:
                            king["elixir"] = elixir
                        return {"offsets": king, "coords": (ax, ay), "base": base}
                    index = data.find(pat, index + 1)
                if len(data) > 64 * 1024 * 1024:
                    break
        return None

    def _find_deck(self, head: bytes) -> int | None:
        """First offset with eight consecutive plausible card GIDs."""
        for off in range(0x100, len(head) - 32, 4):
            vals = [_u32(head, off + i * 4) for i in range(8)]
            if all(v is not None and CARD_GID_MIN <= v <= CARD_GID_MAX for v in vals):
                return off
        return None

    def _find_elixir(self, head: bytes) -> int | None:
        """A dword in 0..105000 near the king extension's end."""
        for off in range(0x200, len(head) - 4, 4):
            value = _u32(head, off)
            if value is not None and 0 <= value <= 105000:
                return off
        return None

    # -- primitive reads ------------------------------------------------

    def _read_u32(self, addr: int) -> int | None:
        return _u32(self.mem.read(addr, 4), 0)

    def _read_i32(self, addr: int) -> int | None:
        return _i32(self.mem.read(addr, 4), 0)

    def _read_u64(self, addr: int) -> int | None:
        return _u64(self.mem.read(addr, 8), 0)

    # -- king discovery -------------------------------------------------

    def _scan_pattern(
        self, pattern: bytes, budget: float = 140.0, prefixes: tuple[str, ...] = ()
    ) -> list[int]:
        """Find a raw byte pattern in readable native regions, chunked.

        ``prefixes`` restricts the scan to region paths containing one of the
        strings (e.g. ``scudo:primary``), which is where engine objects live.
        """
        out: list[int] = []
        started = time.monotonic()
        for region in self.mem.maps:
            if not region.scannable():
                continue
            if prefixes and not any(p in region.path for p in prefixes):
                continue
            offset = 0
            while offset < region.size:
                if time.monotonic() - started > budget:
                    return out
                size = min(CHUNK, region.size - offset)
                data = self.mem.read(region.start + offset, size)
                if not data:
                    offset += size
                    continue
                index = data.find(pattern)
                while index >= 0:
                    out.append(region.start + offset + index)
                    index = data.find(pattern, index + len(pattern))
                offset += size
        return out

    def _tower_at(self, coord_addr: int, pair: tuple[int, int]) -> dict | None:
        """Validate a coordinate hit as a tower character and return it."""
        for back in (CHAR_OFFSETS["x"], 0x7C, 0x80, 0x74, 0x78, 0x84, 0x70, 0x88):
            base = coord_addr - back
            if base <= 0:
                continue
            head = self.mem.read(base, 0xB0)
            if len(head) < 0xB0:
                continue
            vptr = _u64(head, 0)
            gid = _u32(head, 8)
            team = _i32(head, CHAR_OFFSETS["team"])
            if not vptr or not (self.mem.in_module(vptr) or self.mem.in_mapped(vptr)):
                continue
            if gid is None or not (INSTANCE_MIN <= gid <= 5_100_000):
                continue
            if team not in (0, 1):
                continue
            if struct.unpack_from("<ii", head, back) != pair:
                continue
            x, y = struct.unpack_from("<ii", head, back)
            return {"base": base, "vptr": vptr, "gid": gid,
                    "team": team, "x": x, "y": y, "coord_off": back}
        return None
    def _scan_towers(self, budget: float = 140.0) -> list[dict]:
        """Scan every readable region for the six tower coordinate anchors."""
        pairs = list(PRINCESS_ANCHORS) + list(KING_ANCHORS)
        patterns = [(pair, struct.pack("<ii", *pair)) for pair in pairs]
        out: list[dict] = []
        seen: set[int] = set()
        started = time.monotonic()
        for region in self.mem.maps:
            if not region.scannable():
                continue
            offset = 0
            while offset < region.size:
                if time.monotonic() - started > budget:
                    return out
                size = min(CHUNK, region.size - offset)
                data = self.mem.read(region.start + offset, size)
                if not data:
                    offset += size
                    continue
                for pair, pattern in patterns:
                    index = data.find(pattern)
                    while index >= 0:
                        coord_addr = region.start + offset + index
                        key = coord_addr - CHAR_OFFSETS["x"]
                        if key not in seen:
                            seen.add(key)
                            info = self._tower_at(coord_addr, pair)
                            if info is not None:
                                info["region"] = (region.start, region.end, region.path)
                                out.append(info)
                        index = data.find(pattern, index + 1)
                offset += size
        return out

    def _struct_at(self, base: int) -> dict | None:
        """Validate an object base as a LogicCharacter without an anchor."""
        head = self.mem.read(base, 0xB0)
        if len(head) < 0xB0:
            return None
        vptr = _u64(head, 0)
        gid = _u32(head, 8)
        team = _i32(head, CHAR_OFFSETS["team"])
        x = _i32(head, CHAR_OFFSETS["x"])
        y = _i32(head, CHAR_OFFSETS["y"])
        if not vptr or not (self.mem.in_module(vptr) or self.mem.in_mapped(vptr)):
            return None
        if gid is None or not (INSTANCE_MIN <= gid <= 5_100_000):
            return None
        if team not in (0, 1) or x is None or y is None:
            return None
        if not (0 <= x <= ARENA_W and 0 <= y <= ARENA_H) or x == 0 or y == 0:
            return None
        return {"base": base, "vptr": vptr, "gid": gid,
                "team": team, "x": x, "y": y, "coord_off": CHAR_OFFSETS["x"]}

    def _king_at(self, base: int) -> dict | None:
        """Validate an object base as one of the two KingTowers."""
        if base <= 0:
            return None
        head = self.mem.read(base, 0xB0)
        if len(head) < 0xB0:
            return None
        vptr = _u64(head, 0)
        gid = _u32(head, 8)
        team = _i32(head, CHAR_OFFSETS["team"])
        if not vptr or not self.mem.in_module(vptr):
            return None
        if gid not in (5_000_000, 5_000_003):
            return None
        if team not in (0, 1):
            return None
        return {"base": base, "vptr": vptr, "gid": gid, "team": team}

    def _scan_region(self, region: Region, needle: bytes, limit: int = 40) -> list[int]:
        """Find a byte pattern inside one region, in chunks."""
        out: list[int] = []
        offset = 0
        while offset < region.size:
            data = self.mem.read(region.start + offset, min(CHUNK, region.size - offset))
            if not data:
                break
            pos = 0
            while True:
                i = data.find(needle, pos)
                if i < 0:
                    break
                out.append(region.start + offset + i)
                pos = i + 1
                if len(out) >= limit:
                    return out
            offset += len(data)
        return out

    def _kings_in(self, region: Region) -> list[dict]:
        """Find both kings inside one region by vtable, then by GID."""
        found: list[dict] = []
        seen: set[int] = set()
        off = int(self.derived.vptr_king_off or KING_VPTR_OFF)
        if off and self.mem.module_base is not None:
            needle = struct.pack("<Q", self.mem.module_base + off)
            for hit in self._scan_region(region, needle):
                if hit % 8:
                    continue
                info = self._king_at(hit)
                if info is not None and info["base"] not in seen:
                    seen.add(info["base"])
                    found.append(info)
        if not found:
            # No vtable cache for this build: the instance GID is still a
            # stable signature and works without knowing the vtable.
            for gid in (5_000_000, 5_000_003):
                for hit in self._scan_region(region, struct.pack("<I", gid)):
                    if hit % 4:
                        continue
                    info = self._king_at(hit - 8)
                    if info is not None and info["base"] not in seen:
                        seen.add(info["base"])
                        found.append(info)
        return found

    def _discover_worker(self) -> None:
        try:
            kings: list[dict] = []
            # 0. The unit sweep already found both kings via their HP parents.
            with self._scan_lock:
                hint_rows = [{"base": base, "gid": gid}
                             for gid, base in self._king_hints.items()]
            if len(hint_rows) >= 2:
                kings = hint_rows
            seed_regions: list[Region] = []
            # 1. The region that held the kings last match. They are allocated
            #    in the same scudo region every time, so this is ~1 s.
            start = int(self.derived.king_region_start or 0)
            end = int(self.derived.king_region_end or 0)
            if start and end:
                cached = next((r for r in self.mem.maps
                               if r.start == start and r.end == end), None)
                if cached is not None:
                    seed_regions.append(cached)
            for region in (seed_regions if len(kings) < 2 else []):
                found = self._kings_in(region)
                if len(found) >= 2:
                    kings = found
                    break
            # 2. Any scudo primary heap region, smallest first (kings sit in
            #    normal small allocations, not the multi-megabyte arenas).
            if len(kings) < 2:
                scudo = sorted(
                    (r for r in self.mem.maps
                     if "scudo" in r.path and r.scannable()
                     and r.size <= 64 * 1024 * 1024),
                    key=lambda r: r.size,
                )
                for region in scudo:
                    found = self._kings_in(region)
                    if found:
                        known = {k["base"] for k in kings}
                        kings.extend(k for k in found if k["base"] not in known)
                        if len(kings) >= 2:
                            break
            # 3. Last resort: the old coordinate-anchor scan.
            if not kings:
                kings = self._scan_towers(budget=120.0)
            with self._scan_lock:
                kings = [k for k in kings if k.get("gid") in (5_000_000, 5_000_003)]
                self._kings = kings
                self._set_vptr_offsets(kings)
                if kings:
                    base = int(kings[0]["base"])
                    region = next((r for r in self.mem.maps
                                   if r.start <= base < r.end), None)
                    if region is not None:
                        self.derived.king_region_start = region.start
                        self.derived.king_region_end = region.end
                self.derived.validated = bool(kings)
                self.save_cache()
                self._last_scan = time.monotonic()
                self._discovering = False
            self.debug.offsets(self.derived, self.mem.module_base or 0,
                               self.mem.module_end or 0)
            if kings:
                self.debug.regions(king=[int(kings[0]["base"]),
                                         int(kings[0]["base"]) + 1],
                                   king_region=[
                                       int(self.derived.king_region_start),
                                       int(self.derived.king_region_end),
                                   ])
            self.log(f"memory: found {len(self._kings)} king structs")
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            self.last_error = str(exc)
            with self._scan_lock:
                self._discovering = False
                self._last_scan = time.monotonic()

    def _set_vptr_offsets(self, towers: list[dict]) -> None:
        if self.mem.module_base is None:
            return
        size = (self.mem.module_end or 0) - self.mem.module_base
        for tower in towers:
            vptr = int(tower.get("vptr") or 0)
            if not vptr or not self.mem.in_module(vptr):
                continue
            off = vptr - self.mem.module_base
            if not (0 < off < size):
                continue
            if int(tower.get("gid") or 0) in (5_000_000, 5_000_003):
                self.derived.vptr_king_off = off
            else:
                self.derived.vptr_char_off = off
        if self.derived.vptr_char_off or self.derived.vptr_king_off:
            self.save_cache()

    def _start_discovery(self) -> None:
        with self._scan_lock:
            if self._discovering:
                return
            if time.monotonic() - self._last_scan < 20.0:
                return
            self._discovering = True
        thread = threading.Thread(target=self._discover_worker, daemon=True)
        thread.start()

    def _valid_kings(self) -> list[dict]:
        with self._scan_lock:
            candidates = list(self._kings)
        out: list[dict] = []
        for king in candidates:
            base = int(king.get("base") or 0)
            head = self.mem.read(base, 0xB0)
            if len(head) < 0xB0:
                continue
            vptr = _u64(head, 0)
            gid = _u32(head, 8)
            team = _i32(head, CHAR_OFFSETS["team"])
            if not vptr or not (self.mem.in_module(vptr) or self.mem.in_mapped(vptr)):
                continue
            if gid is None or not (INSTANCE_MIN <= gid <= 5_100_000):
                continue
            if team not in (0, 1):
                continue
            out.append(dict(king, base=base, vptr=vptr, gid=gid, team=team))
        if not out:
            with self._scan_lock:
                self._kings = []
        return out

    # -- one king read --------------------------------------------------

    def _read_king(self, king: dict, want_hand: bool) -> dict | None:
        base = int(king["base"])
        body = self.mem.read(base, 0x380)
        if len(body) < 0x380:
            return None
        vptr = _u64(body, 0)
        gid = _u32(body, 8)
        team = _i32(body, CHAR_OFFSETS["team"])
        if not vptr or not (self.mem.in_module(vptr) or self.mem.in_mapped(vptr)):
            return None
        if gid not in (5_000_000, 5_000_003) or team not in (0, 1):
            return None
        # Cards this player has played, in order, -1 padded. This is the only
        # exact deck source for the opponent: the client is never sent the
        # opponent's full deck, only the cards as they are dropped.
        played_gids = []
        for i in range(8):
            value = _u32(body, 0x2E0 + 4 * i)
            if value is None or value in (0, 0xFFFFFFFF):
                continue
            if CARD_GID_MIN <= value <= CARD_GID_MAX:
                played_gids.append(value)
        played = [CARD_NAMES.get(g, f"card_{g}") for g in played_gids]
        elixir_raw = _i32(body, 0x360)
        elixir = (elixir_raw / 10000.0
                  if elixir_raw is not None and 0 <= elixir_raw <= 110000
                  else None)
        hand_ptr, h_cap, h_sz = struct.unpack_from("<QII", body, 0x268)
        q_ptr, q_cap, q_sz = struct.unpack_from("<QII", body, 0x278)
        hand_idx: tuple[int, ...] = ()
        if (
            want_hand and 0 < h_sz <= 8 and self.mem.in_mapped(hand_ptr)
            and h_cap >= h_sz
        ):
            raw = self.mem.read(hand_ptr, 4 * h_sz)
            if len(raw) >= 4 * h_sz:
                hand_idx = struct.unpack_from(f"<{h_sz}i", raw, 0)
        queue_idx: tuple[int, ...] = ()
        if want_hand and 0 < q_sz <= 8 and self.mem.in_mapped(q_ptr):
            raw = self.mem.read(q_ptr, 4 * q_sz)
            if len(raw) >= 4 * q_sz:
                queue_idx = struct.unpack_from(f"<{q_sz}i", raw, 0)
        return {
            "base": base, "vptr": vptr, "gid": gid, "team": team,
            "x": _i32(body, CHAR_OFFSETS["x"]),
            "y": _i32(body, CHAR_OFFSETS["y"]),
            "played_gids": played_gids, "played": played,
            "elixir": elixir,
            "hand_idx": hand_idx, "hand_size": int(h_sz),
            "queue_idx": queue_idx, "queue_size": int(q_sz),
        }

    # -- polling --------------------------------------------------------

    def reset_match(self) -> None:
        """A new match starts with an empty hand-diff baseline."""
        self._opp_played = []
        self._opp_plays = []
        self._last_hand_read = 0.0
        self._match_clock = 0.0
        # The previous match's KingTower objects are freed and often reused;
        # drop their addresses so the next poll re-finds the live pair (cheap:
        # the last region is cached).
        with self._scan_lock:
            self._kings = []
            self._last_scan = 0.0
        self._king_hints = {}
        self._hp_by_char = {}
        self._towers = []
        self._non_unit_chars = set()
        self._hp_full_at = 0.0

    def ready(self) -> bool:
        return self.available and bool(self._kings)

    def _kings_from_hints(self) -> list[dict]:
        with self._scan_lock:
            hints = dict(self._king_hints)
        return [{"base": base, "gid": gid} for gid, base in hints.items()]

    def poll(self) -> dict:
        """Return the exact live match state read from memory, or ``{}``.

        Fields: ``my_team``, ``elixir``, ``enemy_elixir``, ``enemy_deck``
        (revealed so far), ``enemy_plays``, ``hand``/``next`` (raw deck
        indices). A failed read returns ``{}`` and vision stays authoritative.
        """
        if not self.ensure_attached():
            return {}
        kings = self._valid_kings()
        if len(kings) < 2:
            # The unit sweep sees both kings through their HP components. Use
            # those addresses before paying for a heap scan.
            hints = self._kings_from_hints()
            if hints:
                with self._scan_lock:
                    known = {int(k["base"]) for k in kings}
                    merged = kings + [h for h in hints
                                      if int(h["base"]) not in known]
                    self._kings = merged
                kings = self._valid_kings()
            if len(kings) < 2:
                # Give the unit sweep a moment: it finds both kings through
                # their HP parents without scanning the heap. Only fall back to
                # a heap scan if that has not produced them.
                waiting = (
                    self._unit_run
                    and not self._king_hints
                    and time.monotonic() - self._units_started_at < 8.0
                )
                if not waiting:
                    self._start_discovery()
                return {}
        now = time.monotonic()
        want_hand = now - self._last_hand_read >= 0.25
        states: list[dict] = []
        for king in kings:
            state = self._read_king(king, want_hand)
            if state is not None:
                states.append(state)
        if len(states) < 2:
            return {}
        # A finished match leaves both objects zeroed: no elixir, no played
        # cards and no hand/queue. Do not keep serving them as the live match,
        # and drop the addresses the unit sweep hinted at.
        if all(
            s.get("elixir") in (None, 0)
            and not s.get("played_gids")
            and s.get("queue_size", 0) == 0
            and s.get("hand_size", 0) == 0
            for s in states
        ):
            with self._scan_lock:
                self._kings = []
                self._king_hints = {}
            self._hp_by_char = {}
            self._towers = []
            self._non_unit_chars = set()
            self._hp_full_at = 0.0
            # Let the unit sweep re-find the new match's kings before paying
            # for a heap scan.
            self._units_started_at = time.monotonic()
            return {}
        # Identify the local king without relying on a per-match GID.
        #
        # The client always draws the local player at the bottom of the arena,
        # so the local king has the larger y. That is the strongest test and it
        # is available from the first frame. The hand/queue are the fallback:
        # the opponent's hand is hidden (-1s) and their next-card queue is
        # empty, while ours holds four entries. The old GID fallback remains
        # last because the local/opponent GIDs can swap between matches.
        mine = None
        local_confident = False
        bottom = [s for s in states
                  if (s.get("y") or 0) > ARENA_H // 2]
        top = [s for s in states
               if (s.get("y") or 0) < ARENA_H // 2]
        if len(bottom) == 1 and len(top) == 1:
            mine = bottom[0]
            local_confident = True
        if mine is None:
            queued = [s for s in states if s["queue_size"] == 4]
            if len(queued) == 1:
                mine = queued[0]
                local_confident = True
        if mine is None:
            handed = [s for s in states if s["hand_size"] == 4]
            if len(handed) == 1:
                mine = handed[0]
                local_confident = True
        if mine is None:
            mine = next((s for s in states if s["gid"] == 5_000_003), None)
        if mine is None:
            mine = states[0]
        theirs = next(s for s in states if s is not mine)
        # Expose the real side, not a GID guess. ``team`` is 1 for the local
        # side on this build, but a match can put the local player on side 0.
        local_team = int(mine.get("team") or 0)
        enemy_team = 1 - local_team
        if want_hand:
            self._last_hand_read = now
            self._track_plays(theirs, now)
        self.debug.kings(states, mine)
        self.debug.match(
            f"{int(mine['gid'])}:{int(theirs['gid'])}",
            my_elixir=mine.get("elixir"),
            enemy_elixir=theirs.get("elixir"),
            enemy_deck=theirs.get("played") or [],
            enemy_plays=[p.get("card") for p in self._opp_plays[-16:]],
        )
        return {
            "my_team": local_team,
            "enemy_team": enemy_team,
            "local_confident": local_confident,
            "local_king": int(mine.get("base") or 0),
            "enemy_king": int(theirs.get("base") or 0),
            "elixir": mine.get("elixir"),
            "enemy_elixir": theirs.get("elixir"),
            "deck": [], "hand": [], "next": None,
            "enemy_deck": list(theirs.get("played") or []),
            "enemy_hand": [],
            "enemy_plays": list(self._opp_plays[-16:]),
        }

    def _track_plays(self, theirs: dict, now: float) -> None:
        """New opponent plays = new entries in their played-card list."""
        played = [int(g) for g in theirs.get("played_gids") or ()]
        previous = self._opp_played
        self._opp_played = played
        if not previous:
            # First read of a match: this is the baseline, not a burst of
            # simultaneous plays. The revealed deck still shows these cards.
            return
        if played[: len(previous)] == previous:
            new = played[len(previous):]
        else:
            new = [g for g in played if g not in previous]
        for gid in new:
            name = CARD_NAMES.get(gid, f"card_{gid}")
            self._opp_plays.append({
                "card": name,
                "cost": CARD_COSTS.get(name, 0),
                "charged": True,
                "t": round(self._match_clock, 1),
                "x": 0.0, "y": 0.0, "born": now, "source": "memory",
            })
        self._opp_plays = self._opp_plays[-16:]

    # -- live units -----------------------------------------------------
    #
    # Every character object lives in one scudo heap region per process, and
    # every HitpointComponent in another. A sweep of those two regions yields
    # exact side, position, card and HP for every unit on the field. The sweep
    # is too heavy for the frame loop, so it runs on a daemon thread and
    # ``poll_units`` only ever returns the latest snapshot.

    def start_units(self) -> None:
        """Start the background unit sweep (idempotent)."""
        self._unit_run = True
        self._units_started_at = time.monotonic()
        if self._unit_thread is not None and self._unit_thread.is_alive():
            return
        self._unit_thread = threading.Thread(target=self._unit_worker, daemon=True)
        self._unit_thread.start()

    def stop_units(self) -> None:
        """Pause the sweep and drop the snapshot (lobby / match end)."""
        self._unit_run = False
        with self._unit_lock:
            self._units = []
            self._towers = []
            self._hp_by_char = {}
            self._non_unit_chars = set()

    def poll_units(self) -> list[dict]:
        """Latest exact unit snapshot. Never blocks the frame loop."""
        if not self._unit_run:
            return []
        with self._unit_lock:
            return [dict(u) for u in self._units]

    def poll_towers(self) -> list[dict]:
        """Latest exact tower snapshot (side, lane, HP). Never blocks."""
        if not self._unit_run:
            return []
        with self._unit_lock:
            return [dict(t) for t in self._towers]

    def _unit_worker(self) -> None:
        while self._unit_run:
            started = time.monotonic()
            try:
                if self.available and self.mem.pid is not None:
                    units = self._refresh_units()
                    self.debug.units(units)
                    with self._unit_lock:
                        towers = [dict(t) for t in self._towers]
                        self._units = units
                        self._units_at = time.monotonic()
                    self.debug.towers(towers)
            except (OSError, subprocess.SubprocessError, ValueError) as exc:
                self.last_error = str(exc)
            time.sleep(max(0.05, 0.8 - (time.monotonic() - started)))

    def _battle_objects(self) -> list[tuple[int, bytes, tuple[int, int, int] | None]] | None:
        """Every character in the live GOM, via the stable battle chain.

        Returns ``None`` when the chain is not readable (lobby, loading, a
        different build), so the caller can fall back to the heap sweep. A
        successful read is a few hundred bytes: manager -> state -> mode ->
        game object manager -> object vector.
        """
        base = self.mem.module_base
        if not base:
            return None

        def ptr(addr: int) -> int:
            raw = self.mem.read(addr, 8)
            return _u64(raw, 0) or 0 if len(raw) == 8 else 0

        def i32(addr: int) -> int | None:
            raw = self.mem.read(addr, 4)
            return _i32(raw, 0) if len(raw) == 4 else None

        manager = ptr(base + MANAGER_RVA)
        if not manager or not self.mem.in_mapped(manager):
            return None
        state = ptr(manager + MGR_STATE)
        if not state or not self.mem.in_mapped(state):
            return None
        mode = ptr(state + STATE_MODE)
        if not mode or not self.mem.in_mapped(mode):
            return None
        gom = ptr(mode + MODE_GOM)
        if not gom or not self.mem.in_mapped(gom):
            return None
        objects = ptr(gom + GOM_OBJECTS)
        capacity = i32(gom + GOM_CAPACITY) or 0
        count = i32(gom + GOM_COUNT) or 0
        if not objects or not self.mem.in_mapped(objects):
            return None
        if not (0 < count <= capacity <= 512):
            return None
        out: list[tuple[int, bytes, tuple[int, int, int] | None]] = []
        for index in range(count):
            char = ptr(objects + 8 * index)
            if not char or not self.mem.in_mapped(char):
                continue
            body = self.mem.read(char, 0x140)
            if len(body) < 0x140:
                continue
            vptr = _u64(body, 0)
            if vptr not in (base + KING_VPTR_OFF, base + CHAR_VPTR_OFF):
                continue
            out.append((char, body, self._hp_from_components(char, body)))
        return out

    def _hp_from_components(
        self, char: int, body: bytes
    ) -> tuple[int, int, int] | None:
        """Read HP/max/shield from a character's component vector.

        Component slot 2 is the HitpointComponent on this build, but we match
        by vtable so a component-order change cannot silently read the attack
        or buff component as health.
        """
        base = self.mem.module_base
        if not base:
            return None
        ptr = _u64(body, CHAR_COMPONENTS)
        count = _u32(body, CHAR_COMPONENT_COUNT)
        if not ptr or not count or count > 8 or not self.mem.in_mapped(ptr):
            return None
        for index in range(count):
            raw = self.mem.read(ptr + 8 * index, 8)
            if len(raw) < 8:
                continue
            comp = _u64(raw, 0)
            if not comp or not self.mem.in_mapped(comp):
                continue
            head = self.mem.read(comp, 0x20)
            if len(head) < 0x1C:
                continue
            if _u64(head, 0) != base + HP_VPTR_OFF:
                continue
            hp = _i32(head, 0x10)
            hmax = _i32(head, 0x14)
            shield = _i32(head, 0x18)
            if hp is None or hmax is None or hmax <= 0:
                return None
            return (hp, hmax, shield or 0)
        return None

    def _refresh_units(self) -> list[dict]:
        module_base = self.mem.module_base
        if not module_base:
            return []
        # A relaunch moves libg.so and every object with it.
        if self._unit_base != module_base:
            self._unit_base = module_base
            self._hp_by_char = {}
            self._non_unit_chars = set()
            self._king_hints = {}
            self._hp_full_at = 0.0
        now = time.monotonic()
        # Primary path: the game's own object manager. It is exact, includes
        # every character (including units that have just spawned), and costs
        # only a handful of reads. The heap sweep below remains the fallback
        # for a lobby/loading frame or a future build whose chain moved.
        objects = self._battle_objects()
        if objects:
            units: list[dict] = []
            towers: list[dict] = []
            seen: set[int] = set()
            for char, body, hp_pair in objects:
                if char in seen:
                    continue
                seen.add(char)
                gid = _u32(body, 8)
                if gid in (5_000_000, 5_000_003):
                    with self._scan_lock:
                        self._king_hints[int(gid)] = char
                info = self._unit_from_body(char, body, hp_pair)
                if info is not None:
                    units.append(info)
                    continue
                card = _u32(body, 0xD0)
                if card == TOWER_CARD:
                    tower = self._tower_from_body(char, body, hp_pair, gid)
                    if tower is not None:
                        towers.append(tower)
            with self._unit_lock:
                self._towers = towers
            return units

        # Fallback: scan the HitpointComponent region. Every component's +0x08
        # parent IS the character, so one sweep gives the character list and
        # the health table together.
        if now - self._hp_full_at >= 2.5 or not self._hp_by_char:
            self._hp_by_char = self._scan_hp_map(module_base)
            self._hp_full_at = now
        units = []
        towers = []
        for char in list(self._hp_by_char)[:64]:
            if char in self._non_unit_chars:
                continue
            body = self.mem.read(char, 0xD4)
            # A king is a character too: remember its base for king discovery
            # before the unit filter drops it.
            gid = _u32(body, 8)
            if gid in (5_000_000, 5_000_003):
                with self._scan_lock:
                    self._king_hints[int(gid)] = char
            hp_pair = self._hp_by_char.get(char)
            info = self._unit_from_body(char, body, hp_pair)
            if info is not None:
                units.append(info)
                continue
            # Towers and kings are characters too, but carry no card id.
            # They still have HP and a real side, so keep them for the ESP's
            # exact tower-health overlay.
            card = _u32(body, 0xD0) if len(body) >= 0xD4 else None
            if card == TOWER_CARD:
                tower = self._tower_from_body(char, body, hp_pair, gid)
                if tower is not None:
                    towers.append(tower)
                    continue
            if card is None or card in (0, 0xFFFFFFFF) or not (
                CARD_GID_MIN <= card <= CARD_GID_MAX
            ):
                self._non_unit_chars.add(char)
        with self._unit_lock:
            self._towers = towers
        return units

    def _candidate_regions(self) -> list[Region]:
        """Scudo primary heaps, smallest first. Engine objects live here."""
        return sorted(
            (r for r in self.mem.maps
             if "scudo" in r.path and r.scannable()
             and 4 * 1024 * 1024 <= r.size <= 40 * 1024 * 1024),
            key=lambda r: r.size,
        )

    def _cached_region(self, start: int, end: int) -> Region | None:
        if not (start and end):
            return None
        return next(
            (r for r in self.mem.maps if r.start == start and r.end == end),
            None,
        )

    def _scan_hp_map(self, module_base: int) -> dict[int, tuple[int, int]]:
        """char address -> (hp, max) from a sweep of the HP region."""
        off = int(self.derived.vptr_hp_off or HP_VPTR_OFF)
        if not off:
            return {}
        needle = struct.pack("<Q", module_base + off)

        def read_region(region: Region) -> dict[int, tuple[int, int]]:
            out: dict[int, tuple[int, int]] = {}
            offset = 0
            while offset < region.size:
                data = self.mem.read(region.start + offset,
                                     min(CHUNK, region.size - offset))
                if not data:
                    break
                pos = 0
                while True:
                    i = data.find(needle, pos)
                    if i < 0:
                        break
                    pos = i + 8
                    if i % 8 or i + 0x18 > len(data):
                        continue
                    parent = struct.unpack_from("<Q", data, i + 8)[0]
                    hp = struct.unpack_from("<i", data, i + 0x10)[0]
                    hmax = struct.unpack_from("<i", data, i + 0x14)[0]
                    if parent and 0 < hmax <= 2_000_000 and 0 <= hp <= hmax * 4:
                        out[parent] = (hp, hmax)
                offset += len(data)
            return out

        cached = self._cached_region(
            int(self.derived.hp_region_start or 0),
            int(self.derived.hp_region_end or 0),
        )
        if cached is not None:
            found = read_region(cached)
            if found:
                return found
        best: dict[int, tuple[int, int]] = {}
        best_region: Region | None = None
        for region in self._candidate_regions():
            if cached is not None and region.start == cached.start:
                continue
            found = read_region(region)
            if len(found) > len(best):
                best, best_region = found, region
        if best_region is not None:
            self.derived.hp_region_start = best_region.start
            self.derived.hp_region_end = best_region.end
            self.debug.regions(hp_region=[best_region.start, best_region.end])
            self.save_cache()
        return best

    def _scan_chars(self, module_base: int) -> list[tuple[int, bytes]]:
        """Every character object in the cached char region."""
        off = int(self.derived.vptr_char_off or CHAR_VPTR_OFF)
        if not off:
            return []
        needle = struct.pack("<Q", module_base + off)

        def read_region(region: Region) -> list[tuple[int, bytes]]:
            found: list[tuple[int, bytes]] = []
            offset = 0
            while offset < region.size:
                data = self.mem.read(region.start + offset,
                                     min(CHUNK, region.size - offset))
                if not data:
                    break
                pos = 0
                while True:
                    i = data.find(needle, pos)
                    if i < 0:
                        break
                    pos = i + 8
                    if i % 8:
                        continue
                    body = data[i:i + 0xD4]
                    if len(body) < 0xD4:
                        body = self.mem.read(region.start + offset + i, 0xD4)
                    if self._char_fields(body) is None:
                        continue
                    found.append((region.start + offset + i, body))
                offset += len(data)
            return found

        cached = self._cached_region(
            int(self.derived.char_region_start or 0),
            int(self.derived.char_region_end or 0),
        )
        if cached is not None:
            found = read_region(cached)
            if found:
                return found
        best: list[tuple[int, bytes]] = []
        best_region: Region | None = None
        for region in self._candidate_regions():
            if cached is not None and region.start == cached.start:
                continue
            found = read_region(region)
            if len(found) > len(best):
                best, best_region = found, region
        if best_region is not None:
            self.derived.char_region_start = best_region.start
            self.derived.char_region_end = best_region.end
            self.debug.regions(char_region=[best_region.start, best_region.end])
            self.save_cache()
        return best

    @staticmethod
    def _char_fields(body: bytes) -> dict | None:
        """Validate a character body and return its identity/position."""
        if len(body) < 0xD4:
            return None
        gid = _u32(body, 8)
        card = _u32(body, 0xD0)
        team = _i32(body, 0x9C)
        x = _i32(body, 0xA0)
        y = _i32(body, 0xA4)
        if gid is None or not (INSTANCE_MIN <= gid <= INSTANCE_MAX):
            return None
        if card is None or not (CARD_GID_MIN <= card <= CARD_GID_MAX):
            return None
        if team not in (0, 1) or x is None or y is None:
            return None
        if not (0 < x <= ARENA_W and 0 < y <= ARENA_H):
            return None
        return {"gid": gid, "card": card, "team": team, "x": x, "y": y}

    def _unit_from_body(
        self, char: int, body: bytes,
        hp_pair: tuple[int, int] | tuple[int, int, int] | None
    ) -> dict | None:
        fields = self._char_fields(body)
        if fields is None:
            return None
        # A card newer than the bundled table must still be detected: the
        # uniform character offsets are the source of truth, the name is only
        # a label. Unknown ids show up as card_<id> and get recorded by the
        # debugger so they can be named later.
        name = CARD_NAMES.get(fields["card"], f"card_{fields['card']}")
        hp = hmax = shield = None
        if hp_pair is not None and hp_pair[1] > 0:
            hp, hmax = int(hp_pair[0]), int(hp_pair[1])
            if len(hp_pair) > 2:
                shield = int(hp_pair[2])
        # +0x120 is the unit's level on this build (the same slot the reader
        # calls the subclass level field). Only surface a plausible value; a
        # character that has not been placed yet can still hold a sentinel.
        level = _i32(body, CHAR_OFFSETS["level"])
        if level is not None and not (1 <= level <= 16):
            level = None
        return {
            "gid": fields["gid"],
            "team": fields["team"],
            "card": fields["card"],
            "card_name": name,
            "unit": CARD_UNITS.get(name, name),
            "x": round(fields["x"] / UNITS_PER_TILE, 2),
            "y": round((ARENA_H - fields["y"]) / UNITS_PER_TILE, 2),
            "hp": hp,
            "hp_max": hmax,
            "hp_frac": (max(0.0, min(1.0, hp / hmax))
                        if hp is not None and hmax else 1.0),
            "hp_known": hp is not None,
            "shield": shield,
            "level": level,
            "char": char,
        }

    def _data_id(self, body: bytes) -> int | None:
        """The LogicData row's global id (at row +0x44) for a character."""
        ptr = _u64(body, CHAR_OFFSETS["data"])
        if not ptr or not self.mem.in_mapped(ptr):
            return None
        raw = self.mem.read(ptr + 0x40, 8)
        if len(raw) < 8:
            return None
        # +0x44 is the global id; +0x40 is a small load-order number on this
        # build. Accept the old slot too if a future build moves it back.
        value = _u32(raw, 4)
        if value in (TOWER_DATA_KING, TOWER_DATA_PRINCESS):
            return value
        value = _u32(raw, 0)
        if value in (TOWER_DATA_KING, TOWER_DATA_PRINCESS):
            return value
        return None

    def _tower_from_body(
        self, char: int, body: bytes,
        hp_pair: tuple[int, int] | tuple[int, int, int] | None,
        gid: int | None,
    ) -> dict | None:
        """A tower character (card 0xFFFFFFFF) with exact side/HP/position."""
        if len(body) < 0xD4:
            return None
        team = _i32(body, CHAR_OFFSETS["team"])
        x = _i32(body, CHAR_OFFSETS["x"])
        y = _i32(body, CHAR_OFFSETS["y"])
        if team not in (0, 1) or x is None or y is None:
            return None
        if not (0 < x <= ARENA_W and 0 < y <= ARENA_H):
            return None
        data_id = self._data_id(body)
        name = tower_name(team, x, data_id, gid, y)
        if name is None:
            return None
        hp = hmax = shield = None
        if hp_pair is not None and hp_pair[1] > 0:
            hp, hmax = int(hp_pair[0]), int(hp_pair[1])
            if len(hp_pair) > 2:
                shield = int(hp_pair[2])
        return {
            "name": name,
            "gid": gid,
            "team": int(team),
            "x": round(x / UNITS_PER_TILE, 2),
            "y": round((ARENA_H - y) / UNITS_PER_TILE, 2),
            "hp": hp,
            "hp_max": hmax,
            "hp_known": hp is not None,
            "shield": shield,
            "data_id": data_id,
            "char": char,
        }


def _unused() -> None:  # pragma: no cover - keeps imports honest
    time.monotonic()

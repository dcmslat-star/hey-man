"""Settings the UI edits and the code actually reads.

Every key here is consumed somewhere in the runtime; nothing is cosmetic.
`live` keys apply on the next tick, `restart` keys are fixed when the
session (models / device) is built.
"""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from .paths import resource, writable_dir

DEFAULTS: dict[str, Any] = {
    "connection": {
        "adb": "auto",              # restart: resolved when the session starts
        "device": None,             # restart
        "auto_launch": True,        # live: open Clash Royale when not focused
        "match_resolution": True,   # live: force 720x1280 while running
    },
    "session": {
        "tick_ms": 20,              # live
        "auto_play": True,          # live
        "auto_queue": True,         # live: queue the next match when one ends
        "auto_queue_delay": 3.0,    # live: seconds to wait before leaving/queueing
        "queue_mode": "1v1",        # live: 1v1 | 2v2 | ranked | trophy
        # Per-mode auto-queue settings. Every mode tab the user switches on
        # is selected in game and queued, in this order, one match at a time.
        "queues": {
            "1v1": {"enabled": True, "delay": 3.0},
            "2v2": {"enabled": True, "delay": 3.0},
            "ranked": {"enabled": True, "delay": 3.0},
            "trophy": {"enabled": True, "delay": 3.0},
        },
        "auto_report": False,       # live: report the last opponent after a match
        "report_count": 1,          # live: attempts (the game accepts one report)
        "report_reason": "Inappropriate Name",  # live: reason shown in the report dialog
        "placement_cooldown": 0.25, # live
    },
    "vision": {
        "unit_threshold": 0.30,     # live: this build's model scores real troops ~0.3-0.6
        "small_threshold": 0.12,    # live: tiny troops (spirits, skeletons) peak lower
        "merge_radius": 0.60,       # live
        "card_threshold": 0.45,     # live: cosine below 0.55 is not a card
        "digit_confidence": 0.80,   # restart
        "save_frames": False,       # live
    },
    "strategy": {
        # Which decision engine plays the cards (see bot/engines.py). The
        # ready variants wrap the same tuned policy with different knobs.
        "model": "heuristic",           # live: swaps the policy immediately
        "aggression": 1.05,             # live
        "defence_priority": 1.30,       # live
        "elixir_floor": 0,              # live
        "spell_min_targets": 2,         # live
        "lane_bias": 0.18,              # live
        "use_cycle": True,              # live
        "hero_ability": True,           # live: fire a deployed hero's ability
        # Learned models default to the upstream reference decoder: sampled
        # gate, the model's own placement mask, and no extra safety filter.
        # Turning this off re-enables safe_action around a learned model.
        "reference_attack": True,       # live
        # Review-driven guard: if a learned model puts a lone troop on our back
        # rows while an enemy is already in our half, let Balanced answer that
        # one decision. This is the exact repeatable blunder the match reviews
        # keep finding; it does not touch any other learned play.
        "anti_blunder": True,           # live
        # A learned model that ignores its spells gets one cast for it when
        # Balanced sees a cluster worth the card, or when a damage spell would
        # finish a tower. The Furnace model in particular sat on Poison/Arrows
        # for whole matches.
        "spell_assist": True,           # live
        # A defensive building (cannon/tesla/cage/inferno/bomb tower) is put a
        # few tiles in front of the tower against an incoming win condition, so
        # the push walks to the building while the tower keeps shooting. Every
        # learned model gets this; it is the classic Hog 2.6 cannon pull.
        "building_pull": True,          # live
    },
    # Exact reads from the live game process (read-only /proc/<pid>/mem over
    # adb root). Pixel vision stays the fallback: every field is validated, and
    # a failed read simply leaves the vision estimate in place.
    "memory": {
        "enabled": True,                # live: try the memory reader at all
        "exact_deck": True,             # live: opponent's 8 cards from memory
        "exact_elixir": True,           # live: opponent's live elixir from memory
    },
}

# Keys whose change requires restarting the session, shown in the UI.
RESTART_KEYS = ("connection.adb", "connection.device", "vision.digit_confidence")


def settings_path() -> Path:
    local = writable_dir() / "config.json"
    return local if local.is_file() else resource("config.json")


def _deep_merge(base: dict, override: dict) -> dict:
    out = dict(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def load() -> dict:
    path = settings_path()
    raw: dict = {}
    if path.is_file():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            raw = {}
    return _deep_merge(DEFAULTS, raw)


def save(settings: dict) -> Path:
    path = writable_dir() / "config.json"
    path.write_text(json.dumps(settings, indent=2), encoding="utf-8")
    return path


def get_value(settings: dict, dotted: str, default: Any = None) -> Any:
    cursor: Any = settings
    for part in dotted.split("."):
        if not isinstance(cursor, dict) or part not in cursor:
            return default
        cursor = cursor[part]
    return cursor


def set_value(settings: dict, dotted: str, value: Any) -> dict:
    parts = dotted.split(".")
    cursor = settings
    for part in parts[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[parts[-1]] = value
    return settings


# -- named configurations ------------------------------------------------

CONFIG_DIR = "configs"
_RESERVED = {
    "CON", "PRN", "AUX", "NUL",
    *(f"COM{i}" for i in range(1, 10)),
    *(f"LPT{i}" for i in range(1, 10)),
}


def configs_dir() -> Path:
    path = writable_dir() / CONFIG_DIR
    path.mkdir(parents=True, exist_ok=True)
    return path


def _clean_name(name: str) -> str:
    name = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", str(name or ""))
    name = re.sub(r"\s+", " ", name).strip(" .")
    name = name[:40].strip()
    return name


def _config_path(name: str) -> Path | None:
    clean = _clean_name(name)
    if not clean:
        return None
    stem = clean if clean.upper() not in _RESERVED else f"cfg {clean}"
    return configs_dir() / f"{stem}.json"


def save_config(name: str, settings: dict) -> dict:
    clean = _clean_name(name)
    if not clean:
        raise ValueError("give the configuration a name")
    path = _config_path(clean)
    if path is None:
        raise ValueError("give the configuration a name")
    payload = {"name": clean, "saved": time.time(), "settings": settings}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"name": clean, "saved": payload["saved"]}


def renew_config(name: str, settings: dict) -> dict:
    """Overwrite an existing config with the options in use right now.

    Unlike save_config this never creates a new file, so "Renew" cannot
    silently add a second config when a name was mistyped.
    """
    path = _config_path(name)
    if path is None or not path.is_file():
        raise ValueError("configuration not found - save it first")
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("configuration is unreadable") from exc
    if not isinstance(body, dict) or not isinstance(body.get("settings"), dict):
        raise ValueError("configuration is unreadable")
    actual = str(body.get("name") or _clean_name(name))
    payload = {"name": actual, "saved": time.time(), "settings": settings}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return {"name": actual, "saved": payload["saved"]}


def list_configs() -> list[dict]:
    out: list[dict] = []
    for path in configs_dir().glob("*.json"):
        try:
            body = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(body, dict) or not isinstance(body.get("settings"), dict):
            continue
        try:
            saved = float(body.get("saved") or path.stat().st_mtime)
        except (TypeError, ValueError, OSError):
            saved = 0.0
        out.append({"name": str(body.get("name") or path.stem), "saved": saved})
    return sorted(out, key=lambda c: c["saved"], reverse=True)


def load_config(name: str) -> dict:
    path = _config_path(name)
    if path is None or not path.is_file():
        raise ValueError("configuration not found")
    try:
        body = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ValueError("configuration is unreadable") from exc
    settings = body.get("settings") if isinstance(body, dict) else None
    if not isinstance(settings, dict):
        raise ValueError("configuration is unreadable")
    return _deep_merge(DEFAULTS, settings)


def delete_config(name: str) -> bool:
    path = _config_path(name)
    if path is None or not path.is_file():
        return False
    try:
        path.unlink()
    except OSError:
        return False
    return True

"""Sign-up / sign-in notifications for the owner.

Accounts are local, but every new account is mirrored to Discord through the
admin bot's token and to a local ``user_events.log`` next to the exe. Nothing
here can block a login: delivery runs on a daemon thread and every failure is
swallowed into the local log.

Configuration is read from environment variables first, then from a
``discord.env`` file (next to the exe, in ``dist/``, or in ``tools/``):

    DISCORD_BOT_TOKEN=...            # required for Discord delivery
    DISCORD_GUILD_ID=...             # server to post into
    DISCORD_SIGNUP_CHANNEL_ID=...    # optional, exact channel
    DISCORD_WEBHOOK=...              # optional, takes priority over the bot

Without a channel id the bot posts into the first text channel it can find
whose name mentions signup/user/log/admin, falling back to the first text
channel it can see.
"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

from .paths import writable_dir

API = "https://discord.com/api/v10"
_EVENT_LOG = "user_events.log"
_TIMEOUT = 8


def _candidates() -> list[Path]:
    found = []
    explicit = os.environ.get("CRBOT_DISCORD_ENV", "").strip()
    if explicit:
        found.append(Path(explicit))
    base = writable_dir()
    found.append(base / "discord.env")
    found.append(base.parent / "tools" / "discord.env")
    if getattr(sys, "frozen", False):
        found.append(Path(sys.executable).resolve().parent.parent / "tools" / "discord.env")
    else:
        found.append(Path(__file__).resolve().parent.parent / "tools" / "discord.env")
    seen = set()
    unique = []
    for path in found:
        key = str(path).lower()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _config() -> dict:
    values: dict[str, str] = {}
    for path in _candidates():
        try:
            if not path.is_file():
                continue
            for line in path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                name, _, value = line.partition("=")
                name = name.strip()
                value = value.strip().strip('"').strip("'")
                if name and value and name not in values:
                    values[name] = value
        except OSError:
            continue
    for name in (
        "DISCORD_BOT_TOKEN",
        "DISCORD_GUILD_ID",
        "DISCORD_SIGNUP_CHANNEL_ID",
        "DISCORD_WEBHOOK",
        "CRBOT_SIGNUP_CHANNEL_ID",
    ):
        env = os.environ.get(name, "").strip()
        if env:
            values[name] = env
    return values


def mask_key(key: str) -> str:
    key = (key or "").strip()
    if not key:
        return "-"
    if len(key) <= 8:
        return key[:2] + "***"
    return f"{key[:4]}-****-****-{key[-4:]}"


def _write_local(info: dict) -> None:
    line = (
        f"{info['time']}  {info['event']:<6s}  user={info['username']}  "
        f"plan={info['plan'] or '-'}  expires={info['expires'] or '-'}  "
        f"machine={info['machine']}  key={info['key']}"
    )
    try:
        path = writable_dir() / _EVENT_LOG
        with path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


class _Bot:
    def __init__(self, cfg: dict) -> None:
        self.token = cfg.get("DISCORD_BOT_TOKEN", "")
        self.guild = cfg.get("DISCORD_GUILD_ID", "")
        self.channel = (
            cfg.get("DISCORD_SIGNUP_CHANNEL_ID", "")
            or cfg.get("CRBOT_SIGNUP_CHANNEL_ID", "")
        )
        self.webhook = cfg.get("DISCORD_WEBHOOK", "")

    @property
    def ready(self) -> bool:
        return bool(self.webhook or (self.token and (self.channel or self.guild)))

    def _headers(self) -> dict:
        return {
            "Authorization": f"Bot {self.token}",
            "Content-Type": "application/json",
            "User-Agent": "CRBot/1.0",
        }

    def _find_channel(self) -> str:
        if self.channel:
            return self.channel
        if not (self.token and self.guild):
            return ""
        try:
            response = requests.get(
                f"{API}/guilds/{self.guild}/channels",
                headers=self._headers(),
                timeout=_TIMEOUT,
            )
            channels = response.json()
        except (requests.RequestException, ValueError):
            return ""
        if not isinstance(channels, list):
            return ""
        text = [c for c in channels if isinstance(c, dict) and c.get("type") in (0, 5)]
        hints = ("signup", "sign-up", "sign_up", "users", "userlog", "user-log", "logs", "admin", "bot")
        for channel in text:
            name = str(channel.get("name") or "").lower()
            if any(hint in name for hint in hints):
                return str(channel.get("id") or "")
        return str(text[0].get("id") or "") if text else ""

    def send(self, payload: dict) -> bool:
        if self.webhook:
            try:
                response = requests.post(self.webhook, json=payload, timeout=_TIMEOUT)
                return response.status_code < 300
            except requests.RequestException:
                return False
        channel = self._find_channel()
        if not channel or not self.token:
            return False
        try:
            response = requests.post(
                f"{API}/channels/{channel}/messages",
                headers=self._headers(),
                data=json.dumps(payload),
                timeout=_TIMEOUT,
            )
            return response.status_code < 300
        except requests.RequestException:
            return False


def _embed(info: dict) -> dict:
    signup = info["event"] == "signup"
    return {
        "embeds": [{
            "title": "New sign-up" if signup else "User sign-in",
            "color": 0x35D07F if signup else 0x3B82F6,
            "fields": [
                {"name": "Username", "value": info["username"], "inline": True},
                {"name": "Plan", "value": info["plan"] or "-", "inline": True},
                {"name": "Expires", "value": info["expires"] or "-", "inline": True},
                {"name": "Licence", "value": info["key"], "inline": True},
                {"name": "Machine", "value": info["machine"], "inline": True},
                {"name": "Time (UTC)", "value": info["time"], "inline": False},
            ],
            "footer": {"text": "CR BOT"},
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }]
    }


def deliver(info: dict) -> bool:
    cfg = _config()
    bot = _Bot(cfg)
    if not bot.ready:
        return False
    return bot.send(_embed(info))


def emit(kind: str, username: str, plan: str = "", expires: str = "",
         key: str = "", machine: str = "") -> None:
    """Record an account event locally and push it to Discord in the background."""
    info = {
        "event": kind,
        "username": username,
        "plan": plan or "",
        "expires": expires or "",
        "key": mask_key(key),
        "machine": (machine or "-")[:8],
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
    }
    _write_local(info)
    if kind in ("signup", "login"):
        threading.Thread(target=deliver, args=(info,), daemon=True).start()


def log_path() -> Path:
    return writable_dir() / _EVENT_LOG

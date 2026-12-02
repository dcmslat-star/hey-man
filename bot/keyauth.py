"""KeyAuth license gate.

The desktop UI asks for a licence key once, checks it against the KeyAuth
panel, and remembers it next to the exe. The bot's commands are refused by
the local API until the check succeeds, so the gate is enforced on the Python
side and not just by hiding the screen.
"""
from __future__ import annotations

import base64
import hashlib
import json
import platform
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import requests

from . import signed
from .paths import writable_dir


def _b64(value: str) -> str:
    return base64.b64decode(value).decode("utf-8")


# Kept encoded so a plain strings scan of the binary does not reveal the app
# identity or the seller secret.
APP_NAME = _b64("Q2xhc2ggQm90")
OWNER_ID = _b64("azFrZWpLZ0p2MQ==")
APP_SECRET = _b64(
    "YmUyYTU4MmNkNDI2MDYxMTYwODBmZWY0MTZkY2I1YjU3YmFjODg5MjlmMDU2Nzk5N2NhNmYyNzAwZjExNDRmOQ=="
)
VERSION = "1.0"
API_HOSTS = (
    _b64("aHR0cHM6Ly9rZXlhdXRoLndpbi9hcGkvMS4zLw=="),
    _b64("aHR0cHM6Ly9rZXlhdXRoLmNvbS9hcGkvMS4zLw=="),
)


def hardware_id() -> str:
    """A stable id for this Windows install, hashed before it leaves the PC."""
    raw = ""
    try:
        import winreg

        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Cryptography"
        ) as key:
            raw = str(winreg.QueryValueEx(key, "MachineGuid")[0])
    except Exception:  # noqa: BLE001
        raw = f"{platform.node()}-{uuid.getnode()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class KeyAuth:
    def __init__(self, store: Path | str | None = None) -> None:
        self._lock = threading.Lock()
        self._store = Path(store) if store else writable_dir() / "auth.json"
        self._hwid = hardware_id()
        self._sessionid: str | None = None
        self._key: str | None = None
        self._authenticated = False
        self._checking = False
        self._message = ""
        self._profile: dict = {}
        self._watchdog: threading.Thread | None = None
        self._watch_stop = threading.Event()
        self._load()

    # -- persistence ----------------------------------------------------

    def _load(self) -> None:
        try:
            data = json.loads(self._store.read_text(encoding="utf-8"))
            key = str(data.get("key") or "").strip()
            if key:
                self._key = key
        except (OSError, ValueError):
            pass

    def _save(self, key: str) -> None:
        try:
            self._store.write_text(
                json.dumps({"key": key}, indent=2), encoding="utf-8"
            )
        except OSError:
            pass

    def _forget(self) -> None:
        try:
            self._store.unlink(missing_ok=True)
        except OSError:
            pass

    # -- KeyAuth requests ----------------------------------------------

    def _post(self, data: dict) -> dict:
        last_error = "could not reach KeyAuth"
        for host in API_HOSTS:
            try:
                response = requests.post(host, data=data, timeout=15)
            except requests.RequestException as exc:
                last_error = f"network error: {exc.__class__.__name__}"
                continue
            text = response.text.strip()
            if not text:
                last_error = f"empty response (HTTP {response.status_code})"
                continue
            try:
                body = json.loads(text)
            except ValueError:
                last_error = f"bad response (HTTP {response.status_code})"
                continue
            if isinstance(body, dict):
                return body
            last_error = "unexpected response"
        return {"success": False, "message": last_error}

    def _init_locked(self) -> dict:
        body = self._post({
            "type": "init",
            "ver": VERSION,
            "hash": "",
            "name": APP_NAME,
            "ownerid": OWNER_ID,
        })
        if not body.get("success"):
            return body
        self._sessionid = body.get("sessionid")
        return body

    @staticmethod
    def _subscription(profile: dict, key: str | None) -> dict:
        """The subscription that belongs to the key that was used.

        KeyAuth returns every subscription on the account; the licence card
        must show the one this login actually authenticated with, so match on
        the key first and only fall back to the first entry.
        """
        subs = profile.get("subscriptions")
        if isinstance(subs, dict):
            subs = [subs]
        if not isinstance(subs, list):
            subs = []
        subs = [s for s in subs if isinstance(s, dict)]
        if not subs:
            # Some panels return the expiry fields at the top level.
            return profile if profile.get("expiry") is not None else {}
        if key:
            wanted = key.strip().lower()
            for sub in subs:
                if str(sub.get("key") or "").strip().lower() == wanted:
                    return sub
        return subs[0]

    @staticmethod
    def _stamp(value) -> int | None:
        try:
            stamp = int(float(value))
        except (TypeError, ValueError):
            return None
        return stamp if stamp > 0 else None

    @staticmethod
    def _date_text(value) -> str:
        stamp = KeyAuth._stamp(value)
        if stamp is None:
            return ""
        return datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%d %H:%M")

    @staticmethod
    def _left_text(seconds: int) -> str:
        if seconds <= 0:
            return "expired"
        days, rem = divmod(int(seconds), 86400)
        hours = rem // 3600
        if days:
            return f"{days}d {hours}h left"
        minutes = max(1, rem // 60)
        return f"{minutes}m left"

    @classmethod
    def _expiry(cls, sub: dict) -> tuple[str, str]:
        stamp = cls._stamp(sub.get("expiry"))
        if stamp is None:
            return "lifetime", "never expires"
        left = sub.get("timeleft")
        try:
            left = int(float(left))
        except (TypeError, ValueError):
            left = stamp - int(datetime.now(timezone.utc).timestamp())
        return (
            datetime.fromtimestamp(stamp, timezone.utc).strftime("%Y-%m-%d %H:%M"),
            cls._left_text(left),
        )

    def _apply_profile(self, info: dict, key: str | None = None) -> None:
        info = info if isinstance(info, dict) else {}
        sub = self._subscription(info, key)
        expires, time_left = self._expiry(sub)
        license_key = str(sub.get("key") or key or "").strip()
        username = str(info.get("username") or info.get("user") or "").strip()
        # KeyAuth uses the key itself as the username when a key was made under
        # "none". Showing that in both rows duplicates the key, so treat it as
        # "no account linked" and let the License key row be the only place the
        # key appears.
        if username and license_key and username.lower() == license_key.lower():
            username = ""
        self._profile = {
            "username": username,
            "plan": str(sub.get("subscription") or "default"),
            "level": str(sub.get("level") or ""),
            "expires": expires,
            "time_left": time_left,
            "license": license_key,
            "created": self._date_text(info.get("createdate")),
            "last_login": self._date_text(info.get("lastlogin")),
            "ip": str(info.get("ip") or ""),
        }

    def _apply_signed(self, profile: dict) -> None:
        self._profile = {
            "username": "",
            "plan": profile.get("plan") or "signed",
            "level": "signed",
            "expires": profile.get("expires") or "",
            "time_left": profile.get("time_left") or "expired",
            "license": profile.get("license") or "",
            "created": "",
            "last_login": "",
            "ip": "",
            "signed": True,
            "serial": profile.get("serial") or "",
        }

    def _license_locked(self, key: str) -> dict:
        # Signed keys (minted by the Discord bot) are checked offline: the
        # signature and expiry are inside the key, so no KeyAuth round trip is
        # needed and the key still works when the panel is unreachable.
        if signed.is_signed(key):
            profile = signed.verify(key)
            if not profile:
                self._authenticated = False
                self._message = "This licence key is not valid."
                return {"success": False, "message": self._message}
            self._apply_signed(profile)
            if self._expired():
                self._authenticated = False
                self._message = "license expired"
                return {"success": False, "message": "license expired"}
            self._authenticated = True
            self._message = "logged in"
            return {"success": True, "message": self._message}
        if not self._sessionid:
            init = self._init_locked()
            if not init.get("success"):
                return init
        body = self._post({
            "type": "license",
            "key": key,
            "hwid": self._hwid,
            "sessionid": self._sessionid,
            "name": APP_NAME,
            "ownerid": OWNER_ID,
        })
        if body.get("success"):
            # KeyAuth stores the first machine's HWID on the key. If the reply
            # names a different device, refuse even when the panel's own HWID
            # lock is switched off.
            key_hwid = str((body.get("info") or {}).get("hwid") or "").strip()
            if key_hwid and key_hwid.lower() != self._hwid.lower():
                self._authenticated = False
                self._message = "This licence is locked to another device."
                return {"success": False, "message": self._message}
            self._authenticated = True
            self._message = body.get("message", "logged in")
            self._apply_profile(body.get("info") or {}, key)
            if self._expired():
                self._authenticated = False
                self._message = "license expired"
                return {"success": False, "message": "license expired"}
        else:
            self._authenticated = False
            self._message = body.get("message", "license rejected")
        return body

    # -- public ---------------------------------------------------------

    def _expired(self) -> bool:
        return (
            self._profile.get("expires", "lifetime") not in ("lifetime", "unknown")
            and self._profile.get("time_left") == "expired"
        )

    def start_watchdog(self, interval: float = 180.0) -> None:
        """Re-check the licence while the bot runs, so a revoked or expired
        key stops working instead of lasting until the app is closed."""
        if self._watchdog is not None:
            return

        def run() -> None:
            while not self._watch_stop.wait(interval):
                if not self._authenticated:
                    continue
                with self._lock:
                    if not self._authenticated or not self._key:
                        continue
                    self._sessionid = None
                    body = self._license_locked(self._key)
                    message = str(body.get("message") or "").lower()
                    if not body.get("success") and any(
                        hint in message
                        for hint in ("network error", "could not reach",
                                     "bad response", "empty response")
                    ):
                        # A network blip is not a revoked licence: keep the
                        # session alive and retry on the next pass.
                        self._authenticated = True
                        continue
                    if not body.get("success") or self._expired():
                        self._authenticated = False
                        self._profile = {}
                        self._message = body.get("message", "license expired")

        self._watchdog = threading.Thread(
            target=run, name="license-watchdog", daemon=True
        )
        self._watchdog.start()

    def _var_request(self, kind: str, name: str, key: str, data: str | None = None) -> str:
        """Read/write a KeyAuth variable stored on the licence itself."""
        key = (key or self._key or "").strip()
        if not key:
            return ""
        with self._lock:
            if not self._sessionid:
                init = self._init_locked()
                if not init.get("success"):
                    return ""
            payload = {
                "type": kind,
                "var": name,
                "sessionid": self._sessionid,
                "name": APP_NAME,
                "ownerid": OWNER_ID,
                "key": key,
            }
            if data is not None:
                payload["data"] = data
            body = self._post(payload)
        if not body.get("success"):
            return ""
        # setvar replies carry no "response" field, but the write still needs
        # to report success to callers.
        return str(body.get("response") or ("1" if kind == "setvar" else ""))

    def set_var(self, name: str, data: str, key: str | None = None) -> bool:
        return bool(self._var_request("setvar", name, key or "", data))

    def get_var(self, name: str, key: str | None = None) -> str:
        return self._var_request("getvar", name, key or "")

    def login(self, key: str, remember: bool = True) -> dict:
        key = (key or "").strip()
        if not key:
            return {"ok": False, "message": "enter a license key"}
        with self._lock:
            self._sessionid = None
            body = self._license_locked(key)
            if body.get("success"):
                self._key = key
                if remember:
                    self._save(key)
                return {"ok": True, "message": self._message}
            return {"ok": False, "message": self._message}

    def adopt(self, other: "KeyAuth") -> None:
        """Take over a session that a throwaway probe already verified.

        Used when redeeming a second key: a rejected candidate must not sign
        the account out of the valid licence it is already using.
        """
        with self._lock, other._lock:
            self._key = other._key
            self._authenticated = other._authenticated
            self._profile = dict(other._profile)
            self._message = other._message
            self._sessionid = other._sessionid
        if self._key:
            self._save(self._key)

    def restore(self) -> bool:
        """Re-validate the remembered key (used on startup)."""
        with self._lock:
            if not self._key:
                return False
            self._checking = True
            try:
                self._sessionid = None
                body = self._license_locked(self._key)
                return bool(body.get("success"))
            finally:
                self._checking = False

    def start_restore(self) -> None:
        if not self._key:
            return

        def run() -> None:
            self.restore()

        threading.Thread(target=run, daemon=True).start()

    def logout(self) -> None:
        with self._lock:
            self._authenticated = False
            self._profile = {}
            self._message = "signed out"
            self._sessionid = None
            self._key = None
            self._forget()

    def status(self) -> dict:
        return {
            "authenticated": self._authenticated,
            "checking": self._checking,
            "message": self._message,
            "remembered": bool(self._key),
            **self._profile,
        }

    def remember(self, key: str) -> None:
        """Persist a key that was already validated (renewal / restore)."""
        key = (key or "").strip()
        if not key:
            return
        with self._lock:
            self._key = key
            self._save(key)

    def saved_key(self) -> str:
        """The key remembered from a previous activation on this PC."""
        return self._key or ""

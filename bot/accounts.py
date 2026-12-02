"""Local accounts, with a licence redeemed separately from the sign-up.

Sign-up only needs a username and password, so anyone can create an account.
The account then opens Products but every other channel stays locked until a
licence key is redeemed there: the key is checked once (offline Ed25519 keys
or KeyAuth), then bound to the account and this Windows install. Signing in
afterwards needs only the username and password - the saved key is re-checked
silently so an expired or revoked licence still locks the bot again.

Passwords are stored as salted PBKDF2-SHA256 hashes. Accounts are bound to
this Windows install and live next to the exe in ``accounts.json``.
"""
from __future__ import annotations

import base64
import ctypes
import hashlib
import hmac
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

from .keyauth import KeyAuth, hardware_id
from .paths import writable_dir
from . import notify, signed

USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]{3,32}$")
MIN_PASSWORD = 6
_ITERATIONS = 240_000
# KeyAuth variable that mirrors the account record for one licence key, so the
# same username/password works on any PC that uses it. Variable names are
# app-wide, so the key is hashed into the name to keep every key separate.
def _remote_var(key: str) -> str:
    digest = hashlib.sha256(str(key).strip().lower().encode("utf-8")).hexdigest()[:24]
    return f"crbot_acc_{digest}"

# KeyAuth failures that mean "we could not ask" rather than "the key is bad".
_OFFLINE_HINTS = ("network error", "could not reach", "bad response", "empty response")


# -- saved credential vault ------------------------------------------------
# "Remember me" keeps the username/password in a small file encrypted with
# Windows DPAPI. That ties the file to this Windows account on this machine:
# copying it to another PC or user does not reveal anything. It only saves
# typing - the licence key is still re-checked with KeyAuth on every launch.

class _DataBlob(ctypes.Structure):
    _fields_ = [
        ("cbData", ctypes.c_uint32),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


def _dpapi(data: bytes, protect: bool) -> bytes:
    if not sys.platform.startswith("win"):
        raise OSError("DPAPI is only available on Windows")
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(data, len(data))
    blob_in = _DataBlob(len(data), ctypes.cast(buf, ctypes.POINTER(ctypes.c_char)))
    blob_out = _DataBlob()
    call = crypt32.CryptProtectData if protect else crypt32.CryptUnprotectData
    ok = call(
        ctypes.byref(blob_in), None, None, None, None, 0, ctypes.byref(blob_out)
    )
    if not ok:
        raise OSError("DPAPI call failed")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


class AccountStore:
    def __init__(
        self,
        path: str | Path | None = None,
        auth: KeyAuth | None = None,
        logger=None,
    ) -> None:
        self._path = Path(path) if path else Path(
            os.environ.get("CRBOT_ACCOUNTS") or writable_dir() / "accounts.json"
        )
        self._auth = auth or KeyAuth()
        self._lock = threading.Lock()
        self._current: str | None = None
        self._hwid = hardware_id()
        # Optional sink for the in-app log (seen on the Log tab).
        self._logger = logger
        # Saved-credential vault ("remember me"), read lazily.
        self._vault_path = self._path.with_name("login.dat")
        self._vault: dict | None = None
        self._vault_loaded = False

    # -- storage --------------------------------------------------------

    def _load(self) -> dict:
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {}
        if not isinstance(data, dict) or not isinstance(data.get("users"), dict):
            data = {"version": 1, "users": {}}
        data.setdefault("version", 1)
        if not isinstance(data.get("key_locks"), dict):
            data["key_locks"] = {}
        return data

    def _save(self, data: dict) -> bool:
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
            tmp.replace(self._path)
            return True
        except OSError:
            return False

    # -- saved credentials ----------------------------------------------

    def _vault_read(self) -> dict | None:
        if self._vault_loaded:
            return self._vault
        self._vault_loaded = True
        self._vault = None
        try:
            blob = self._vault_path.read_bytes()
        except OSError:
            return None
        try:
            data = json.loads(_dpapi(blob, protect=False).decode("utf-8"))
        except Exception:  # noqa: BLE001 - unreadable vault means "no saved login"
            return None
        if not isinstance(data, dict):
            return None
        username = str(data.get("username") or "").strip()
        password = str(data.get("password") or "")
        if not username or not password:
            return None
        self._vault = {"username": username, "password": password}
        return self._vault

    def saved_login(self) -> dict | None:
        """The remembered username/password, or None when nothing is saved."""
        return self._vault_read()

    def saved_login_user(self) -> str:
        cred = self._vault_read()
        return str(cred["username"]) if cred else ""

    def remember_login(self, username: str, password: str) -> bool:
        """Save the credentials so the next launch can sign in automatically."""
        username = (username or "").strip()
        password = password or ""
        if not username or not password:
            return False
        payload = json.dumps({
            "username": username,
            "password": password,
            "saved": int(time.time()),
        }).encode("utf-8")
        try:
            blob = _dpapi(payload, protect=True)
            self._vault_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._vault_path.with_suffix(".tmp")
            tmp.write_bytes(blob)
            tmp.replace(self._vault_path)
        except Exception:  # noqa: BLE001 - remembering is a convenience, not a gate
            return False
        self._vault = {"username": username, "password": password}
        self._vault_loaded = True
        return True

    def forget_login(self) -> None:
        """Drop the saved credentials (used on an explicit sign-out)."""
        self._vault = None
        self._vault_loaded = True
        try:
            self._vault_path.unlink()
        except OSError:
            pass

    def auto_login(self) -> dict:
        """Sign in from the vault, if one exists. Must still pass the licence."""
        cred = self._vault_read()
        if not cred:
            return {"ok": False, "message": "", "auto": False}
        result = dict(self.login(cred["username"], cred["password"]))
        result["auto"] = True
        result.setdefault("username", cred["username"])
        return result

    # -- helpers --------------------------------------------------------

    @staticmethod
    def _hash(password: str, salt: bytes) -> str:
        return hashlib.pbkdf2_hmac(
            "sha256", password.encode("utf-8"), salt, _ITERATIONS
        ).hex()

    @staticmethod
    def _pack_key(key: str) -> str:
        return base64.b64encode(key.encode("utf-8")).decode("ascii")

    @staticmethod
    def _key_id(key: str) -> str:
        return hashlib.sha256(key.strip().encode("utf-8")).hexdigest()[:32]

    @staticmethod
    def _unpack_key(value: str) -> str:
        try:
            return base64.b64decode(value.encode("ascii")).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            return ""

    # -- remote directory ----------------------------------------------

    def _remote_push(self, key: str, username: str, record: dict) -> bool:
        """Mirror the account onto the licence key (best effort)."""
        if not key:
            return False
        payload = {
            "username": username,
            "salt": record.get("salt"),
            "hash": record.get("hash"),
            "hwid": record.get("hwid"),
            "created": record.get("created"),
            "updated": int(time.time()),
        }
        try:
            return bool(self._auth.set_var(_remote_var(key), json.dumps(payload), key=key))
        except Exception:  # noqa: BLE001
            return False

    def _remember(self, key: str) -> None:
        """Persist the validated key when the auth backend supports it."""
        remember = getattr(self._auth, "remember", None)
        if callable(remember):
            remember(key)

    def _remote_clear(self, key: str) -> None:
        """Retire the old key's directory entry after a renewal."""
        if not key:
            return
        try:
            self._auth.set_var(_remote_var(key), "{}", key=key)
        except Exception:  # noqa: BLE001
            pass

    @classmethod
    def _password_ok(cls, record: dict, password: str) -> bool:
        try:
            salt = base64.b64decode(str(record.get("salt") or "").encode("ascii"))
        except (ValueError, TypeError):
            return False
        expected = str(record.get("hash") or "")
        return bool(
            salt
            and expected
            and hmac.compare_digest(cls._hash(password, salt), expected)
        )

    def _remote_lookup(self, key: str, username: str) -> dict | None:
        """Find an account saved on this licence by another install."""
        if not key:
            return None
        try:
            raw = self._auth.get_var(_remote_var(key), key=key)
        except Exception:  # noqa: BLE001
            return None
        if not raw:
            return None
        try:
            data = json.loads(raw)
        except ValueError:
            return None
        if not isinstance(data, dict):
            return None
        if str(data.get("username") or "").lower() != username.lower():
            return None
        if not data.get("salt") or not data.get("hash"):
            return None
        return data

    def count(self) -> int:
        with self._lock:
            return len(self._load()["users"])

    def current(self) -> str | None:
        return self._current

    def _audit(self, kind: str, username: str) -> None:
        """Mirror the event to Discord + the local user log."""
        profile = self._auth.status()
        notify.emit(
            kind,
            username,
            plan=str(profile.get("plan") or ""),
            expires=str(profile.get("expires") or ""),
            key=str(profile.get("license") or ""),
            machine=self._hwid,
        )
        if self._logger is not None:
            try:
                self._logger(
                    f"{kind}: {username} (plan={profile.get('plan') or '-'}, "
                    f"expires={profile.get('expires') or '-'})"
                )
            except Exception:  # noqa: BLE001
                pass

    # -- public ---------------------------------------------------------

    def _register_keyless(self, username: str, password: str) -> dict:
        """Create a plain username/password account with no licence linked.

        Sign-up is open to everyone: the account can sign in and browse
        Products, but the rest of the app stays locked until a key is redeemed
        there. That keeps the account independent from the key, so a user can
        replace an expired licence without losing their login.
        """
        now = int(time.time())
        salt = hashlib.sha256(f"{username}:{time.time_ns()}".encode()).digest()[:16]
        record = {
            "salt": base64.b64encode(salt).decode("ascii"),
            "hash": self._hash(password, salt),
            "created": now,
            "key": "",
            "hwid": self._hwid,
            "last_login": now,
        }
        with self._lock:
            data = self._load()
            if username.lower() in (n.lower() for n in data["users"]):
                return {
                    "ok": False,
                    "message": "That username is already taken. Sign in instead.",
                }
            data["users"][username] = record
            saved = self._save(data)
        if not saved:
            return {"ok": False, "message": "Could not save the account (file permission)."}
        self._current = username
        self._audit("signup", username)
        return {
            "ok": True,
            "message": "Account created. Add your licence key in Products to unlock the bot.",
        }

    def register(self, username: str, password: str, key: str = "") -> dict:
        """Create an account, or renew an existing one with a new licence.

        A key is optional when creating an account: without one it is a plain
        account that can only open Products until a licence is redeemed. When
        the username already exists on this device, the correct password is
        the proof of ownership and a supplied key renews it.
        """
        username = (username or "").strip()
        password = password or ""
        key = (key or "").strip()
        if not USERNAME_RE.match(username):
            return {
                "ok": False,
                "message": "Username must be 3-32 letters, digits, _ . or -.",
            }
        if len(password) < MIN_PASSWORD:
            return {"ok": False, "message": f"Password needs at least {MIN_PASSWORD} characters."}
        if not key:
            return self._register_keyless(username, password)

        with self._lock:
            data = self._load()
            users = data["users"]
            existing_name = next(
                (name for name in users if name.lower() == username.lower()), None
            )
            existing = users.get(existing_name) if existing_name else None
            owner = data["key_locks"].get(self._key_id(key))

        if owner and owner != self._hwid:
            return {
                "ok": False,
                "message": "This licence key is already locked to another device.",
            }

        renewing = existing is not None
        if existing is not None:
            # Only the person who knows the account password can move it to a
            # new key. This keeps a public username from being stolen.
            if not self._password_ok(existing, password):
                return {
                    "ok": False,
                    "message": "That username is already taken. Sign in with its password, or choose another username.",
                }
            if existing.get("hwid") and existing["hwid"] != self._hwid:
                return {"ok": False, "message": "This account belongs to another machine."}
            current_key = self._unpack_key(str(existing.get("key") or ""))
            if current_key and self._key_id(current_key) == self._key_id(key):
                return {
                    "ok": False,
                    "message": "That licence is already linked to this account - sign in instead.",
                }

        # The key is the only proof of purchase; validate it before touching
        # anything so a bogus key cannot reserve a username.
        result = self._auth.login(key, remember=False)
        if not result.get("ok"):
            message = str(result.get("message") or "Licence rejected.")
            low = message.lower()
            if "expired" in low:
                message = "That licence key has expired. Enter a new key to renew this account."
            elif "another device" in low or "locked" in low:
                message = "That licence key is locked to another device."
            elif any(word in low for word in ("invalid", "rejected", "signature", "not found")):
                message = "That licence key is invalid."
            return {"ok": False, "message": message}

        # A key holds exactly one account, wherever it was created. During a
        # renewal the same username may already be mirrored on the new key.
        try:
            raw = self._auth.get_var(_remote_var(key), key=key)
        except Exception:  # noqa: BLE001
            raw = ""
        if raw:
            try:
                remote = json.loads(raw)
            except ValueError:
                remote = None
            if isinstance(remote, dict):
                holder = str(remote.get("username") or "").strip()
                holder_hwid = str(remote.get("hwid") or "").strip()
                if holder_hwid and holder_hwid != self._hwid:
                    return {
                        "ok": False,
                        "message": "This licence key is already locked to another device.",
                    }
                if holder and holder.lower() != username.lower():
                    return {
                        "ok": False,
                        "message": "This key is already linked to another account.",
                    }
                if holder and not renewing:
                    return {
                        "ok": False,
                        "message": "This key already has an account - sign in instead.",
                    }

        now = int(time.time())
        if renewing:
            with self._lock:
                data = self._load()
                users = data["users"]
                name = next(
                    (n for n in users if n.lower() == username.lower()), None
                )
                record = users.get(name) if name else None
                if record is None:
                    return {"ok": False, "message": "Could not renew this account - try again."}
                if not self._password_ok(record, password):
                    return {
                    "ok": False,
                    "message": "That username is already taken. Sign in with its password, or choose another username.",
                }
                if record.get("hwid") and record["hwid"] != self._hwid:
                    return {"ok": False, "message": "This account belongs to another machine."}
                previous_key = self._unpack_key(str(record.get("key") or ""))
                record["key"] = self._pack_key(key)
                record["hwid"] = self._hwid
                record["last_login"] = now
                record["renewed"] = now
                record["renewals"] = int(record.get("renewals") or 0) + 1
                data["users"][name] = record
                data["key_locks"][self._key_id(key)] = self._hwid
                saved = self._save(data)
            if not saved:
                return {"ok": False, "message": "Could not save the account (file permission)."}
            # Remember the new key locally and mirror the account onto it, so
            # the same credentials work after a restart or reinstall.
            self._remember(key)
            self._remote_push(key, name, record)
            if previous_key and self._key_id(previous_key) != self._key_id(key):
                self._remote_clear(previous_key)
            self._current = name
            self._audit("renew", name)
            return {
                "ok": True,
                "message": "Licence renewed - your account is linked to the new key.",
            }

        salt = hashlib.sha256(f"{username}:{time.time_ns()}".encode()).digest()[:16]
        record = {
            "salt": base64.b64encode(salt).decode("ascii"),
            "hash": self._hash(password, salt),
            "created": now,
            "key": self._pack_key(key),
            "hwid": self._hwid,
            "last_login": now,
        }
        with self._lock:
            data = self._load()
            if username.lower() in (n.lower() for n in data["users"]):
                return {
                    "ok": False,
                    "message": "That username is already taken. Sign in with its password, or choose another username.",
                }
            data["users"][username] = record
            # Lock the licence itself to this machine as well, so the same
            # key cannot be registered again on another install.
            data["key_locks"][self._key_id(key)] = self._hwid
            saved = self._save(data)
        if not saved:
            return {"ok": False, "message": "Could not save the account (file permission)."}
        self._remember(key)
        self._remote_push(key, username, record)
        self._current = username
        self._audit("signup", username)
        return {"ok": True, "message": "Account created."}

    def login(self, username: str, password: str, key: str = "") -> dict:
        username = (username or "").strip()
        password = password or ""
        key = (key or "").strip()
        if not username or not password:
            return {"ok": False, "message": "Enter your username and password."}
        with self._lock:
            users = self._load()["users"]
            name = next(
                (n for n in users if n.lower() == username.lower()), None
            )
            record = users.get(name) if name else None
        found_remote = False
        if not record:
            # Not on this PC yet: ask the account directory saved on the
            # licence, so the same login works after a reinstall or on any
            # machine the key is locked to.
            lookup_key = key or str(getattr(self._auth, "saved_key", lambda: "")() or "")
            remote = self._remote_lookup(lookup_key, username)
            if not remote:
                return {
                    "ok": False,
                    "message": "No account with that username on this PC.",
                }
            record = remote
            name = str(remote.get("username") or username)
            found_remote = True
        if record.get("hwid") and record["hwid"] != self._hwid:
            return {"ok": False, "message": "This account belongs to another machine."}

        try:
            salt = base64.b64decode(str(record.get("salt") or "").encode("ascii"))
        except ValueError:
            salt = b""
        expected = str(record.get("hash") or "")
        if not salt or not expected or not hmac.compare_digest(
            self._hash(password, salt), expected
        ):
            return {"ok": False, "message": "Wrong password."}

        # A record pulled from the licence directory has no packed key of its
        # own: the key we looked it up with is the one it belongs to.
        key = self._unpack_key(str(record.get("key") or "")) or key
        if not key:
            # A keyless account signs in with its password alone. The app
            # opens on Products with every other channel locked until the
            # user redeems a licence there.
            now = int(time.time())
            with self._lock:
                data = self._load()
                if name in data["users"]:
                    data["users"][name]["last_login"] = now
                self._save(data)
            self._current = name
            self._audit("login", name)
            return {
                "ok": True,
                "message": "Signed in. Redeem a licence in Products to unlock the bot.",
            }
        with self._lock:
            owner = self._load()["key_locks"].get(self._key_id(key))
        if owner and owner != self._hwid:
            return {
                "ok": False,
                "message": "This licence key is locked to another device.",
            }
        # Re-check the licence so revocation and expiry still apply, but the
        # user never has to type the key again.
        result = self._auth.login(key, remember=False)
        if not result.get("ok"):
            message = str(result.get("message") or "Licence rejected.")
            low = message.lower()
            if any(hint in low for hint in _OFFLINE_HINTS):
                return {
                    "ok": False,
                    "message": "Could not reach KeyAuth. Check your connection and try again.",
                }
            if "expired" in low:
                return {
                    "ok": False,
                    "message": "Your licence has expired. Open Create account, use the same username and password, and enter a new key to renew it.",
                }
            return {"ok": False, "message": message}

        # Keep the validated key next to the exe so restarts and updates do
        # not ask for it again, and the account stays linked to this device.
        self._remember(key)
        now = int(time.time())
        with self._lock:
            data = self._load()
            if name in data["users"]:
                data["users"][name]["last_login"] = now
            elif found_remote:
                data["users"][name] = {
                    "salt": record.get("salt"),
                    "hash": record.get("hash"),
                    "created": record.get("created") or now,
                    "key": self._pack_key(key),
                    "hwid": self._hwid,
                    "last_login": now,
                }
                data["key_locks"][self._key_id(key)] = self._hwid
            self._save(data)
        # Keep the key's directory entry fresh, so the next device signs in
        # with the same credentials.
        self._remote_push(key, name, data["users"].get(name) or record)
        self._current = name
        self._audit("login", name)
        return {"ok": True, "message": "Signed in."}

    def licensed(self) -> bool:
        """True only when the signed-in account has a live licence linked."""
        name = self._current
        if not name:
            return False
        with self._lock:
            record = self._load()["users"].get(name) or {}
        if not self._unpack_key(str(record.get("key") or "")):
            return False
        return bool(self._auth.status().get("authenticated"))

    def redeem(self, key: str) -> dict:
        """Link a licence key to the signed-in account.

        The key is verified exactly like a sign-up used to verify it, then it
        is bound to this account on this device. Everything outside Products
        unlocks the moment this succeeds.
        """
        key = (key or "").strip()
        name = self._current
        if not name:
            return {"ok": False, "message": "Sign in before redeeming a licence."}
        if not key:
            return {"ok": False, "message": "Enter your licence key."}
        # Signed keys (minted by /keygen and /keydm) are checked offline and
        # have no KeyAuth record, so redemption must not wait on the panel.
        signed_key = signed.is_signed(key)
        with self._lock:
            data = self._load()
            record = data["users"].get(name)
            if record is None:
                return {"ok": False, "message": "Sign in again before redeeming a licence."}
            owner = data["key_locks"].get(self._key_id(key))
        if owner and owner != self._hwid:
            return {"ok": False, "message": "This licence key is locked to another device."}

        # Check the candidate on a throwaway instance: a wrong key must never
        # sign the account out of the licence it already holds.
        try:
            probe = type(self._auth)()
        except Exception:  # noqa: BLE001 - exotic auth backends still work
            probe = KeyAuth()
        result = probe.login(key, remember=False)
        if not result.get("ok"):
            message = str(result.get("message") or "Licence rejected.")
            low = message.lower()
            if any(hint in low for hint in _OFFLINE_HINTS):
                return {
                    "ok": False,
                    "message": "Could not reach the licence server. Check your connection and try again.",
                }
            if "expired" in low:
                return {"ok": False, "message": "That licence key has expired."}
            if "another device" in low or "locked" in low:
                return {"ok": False, "message": "That licence key is locked to another device."}
            return {"ok": False, "message": "That licence key is not valid."}

        # One licence belongs to one account. Reusing a key that is mirrored
        # to a different account is refused; the owner may redeem it again.
        # Signed keys are not on KeyAuth, so skip the remote directory.
        raw = ""
        if not signed_key:
            try:
                raw = probe.get_var(_remote_var(key), key=key)
            except Exception:  # noqa: BLE001
                raw = ""
        if raw:
            try:
                remote = json.loads(raw)
            except ValueError:
                remote = None
            if isinstance(remote, dict):
                holder = str(remote.get("username") or "").strip()
                if holder and holder.lower() != name.lower():
                    return {
                        "ok": False,
                        "message": "This key is already linked to another account.",
                    }

        now = int(time.time())
        with self._lock:
            data = self._load()
            record = data["users"].get(name)
            if record is None:
                return {"ok": False, "message": "Sign in again before redeeming a licence."}
            record["key"] = self._pack_key(key)
            record["hwid"] = self._hwid
            record["licensed_at"] = now
            data["users"][name] = record
            data["key_locks"][self._key_id(key)] = self._hwid
            saved = self._save(data)
        if not saved:
            return {"ok": False, "message": "Could not save the licence (file permission)."}
        # Adopt the verified session only now, so a rejected key left the
        # previous licence untouched.
        adopt = getattr(self._auth, "adopt", None)
        if callable(adopt):
            adopt(probe)
        else:  # simple test/backup backends only expose login()
            self._auth.login(key, remember=False)
        # Remember the validated key so a restart keeps the bot unlocked and
        # the account stays linked to this key on this device.
        self._remember(key)
        if not signed_key:
            self._remote_push(key, name, record)
        self._audit("redeem", name)
        return {"ok": True, "message": "Licence activated - the bot is unlocked."}

    def logout(self) -> None:
        self._current = None
        self._auth.logout()
        # Signing out is deliberate: stop auto-login until they choose to
        # remember again.
        self.forget_login()

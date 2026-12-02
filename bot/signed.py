"""Offline licence keys signed by the owner's Discord bot.

Real KeyAuth keys can only be minted with the paid Seller plan. To hand out
keys without it, the Discord bot signs a small payload with an Ed25519 private
key that never leaves the owner's PC; the app checks the signature against the
public key below. Nothing is stored on a server, so a signed key works on any
machine, offline, until the expiry baked into it.

Format::

    CRBOT-<payload>.<signature>

Both halves are URL-safe base64 without padding. The payload is JSON::

    {"v": 1, "s": "AB12CD34", "p": "pro", "e": 1798770000, "n": "30d"}

``s`` is a unique serial, ``p`` the plan name, ``e`` the expiry (unix time)
and ``n`` an optional note. The signature covers the encoded payload text
exactly as it appears in the key.
"""
from __future__ import annotations

import base64
import json
import time
from datetime import datetime, timezone

PREFIX = "CRBOT-"
# Public half of tools/key_private.pem. Rotating the private key means shipping
# a new build with a new value here; already-issued keys stop verifying.
PUBLIC_KEY = "IHZ6CiZnoDDj7RbADQlhQUIVYY0Ynzhqo+h+Mp9P5PE="


def _b64encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")


def _b64decode(text: str) -> bytes:
    padding = "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text + padding)


def is_signed(key: str) -> bool:
    return str(key or "").strip().upper().startswith(PREFIX)


def _public_key():
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import (
            Ed25519PublicKey,
        )
    except ImportError:  # pragma: no cover - packaging mistake, not user input
        return None
    try:
        return Ed25519PublicKey.from_public_bytes(_b64decode(PUBLIC_KEY))
    except (ValueError, TypeError):
        return None


def _left_text(seconds: int) -> str:
    if seconds <= 0:
        return "expired"
    days, rem = divmod(int(seconds), 86400)
    hours = rem // 3600
    if days:
        return f"{days}d {hours}h left"
    minutes = max(1, rem // 60)
    return f"{minutes}m left"


def verify(key: str) -> dict | None:
    """Return the licence profile for a signed key, or None if it is invalid.

    Expired keys still verify (so the UI can say "expired" instead of
    "invalid"); callers should check ``time_left``.
    """
    key = str(key or "").strip()
    if not is_signed(key):
        return None
    body = key[len(PREFIX):]
    if body.count(".") != 1:
        return None
    payload_text, signature_text = body.split(".", 1)
    public = _public_key()
    if public is None:
        return None
    try:
        public.verify(_b64decode(signature_text), payload_text.encode("ascii"))
    except Exception:  # noqa: BLE001 - bad signature/base64 is simply invalid
        return None
    try:
        payload = json.loads(_b64decode(payload_text).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return None
    if not isinstance(payload, dict) or payload.get("v") != 1:
        return None
    try:
        expires = int(payload.get("e") or 0)
    except (TypeError, ValueError):
        return None
    now = int(time.time())
    left = expires - now if expires else 0
    return {
        "signed": True,
        "serial": str(payload.get("s") or ""),
        "plan": str(payload.get("p") or "signed"),
        "note": str(payload.get("n") or ""),
        "expires_stamp": expires,
        "seconds_left": max(0, left),
        "expires": (
            datetime.fromtimestamp(expires, timezone.utc).strftime("%Y-%m-%d %H:%M")
            if expires
            else "lifetime"
        ),
        "time_left": _left_text(left),
        "license": key,
    }


# -- signing (tools/keymint.py and the Discord bot only) --------------------

def sign(payload: dict, private_key) -> str:
    payload_text = _b64encode(
        json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    )
    signature = private_key.sign(payload_text.encode("ascii"))
    return f"{PREFIX}{payload_text}.{_b64encode(signature)}"

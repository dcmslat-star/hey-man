"""Local HTTP API + static UI for the bot."""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .paths import resource

PORT = 8765
_UI_DIR = resource("ui")


def make_server(worker, auth=None, accounts=None) -> ThreadingHTTPServer:
    if auth is None:
        from .keyauth import KeyAuth

        auth = KeyAuth()
    if accounts is None:
        from .accounts import AccountStore

        accounts = AccountStore(auth=auth)

    class Handler(BaseHTTPRequestHandler):
        server_version = "CRBot/1.0"

        def log_message(self, *args) -> None:  # silence access log
            return

        def _json(self, payload: dict, code: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _file(self, path: Path) -> None:
            if not path.is_file():
                self.send_error(404)
                return
            body = path.read_bytes()
            ctype = {
                ".html": "text/html; charset=utf-8",
                ".css": "text/css; charset=utf-8",
                ".js": "text/javascript; charset=utf-8",
                ".png": "image/png",
                ".jpg": "image/jpeg",
                ".jpeg": "image/jpeg",
                ".webp": "image/webp",
                ".svg": "image/svg+xml",
                ".ico": "image/x-icon",
            }.get(path.suffix.lower(), "application/octet-stream")
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict:
            length = int(self.headers.get("Content-Length", 0) or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                body = {}
            return body if isinstance(body, dict) else {}

        def _signed_in(self) -> bool:
            # An account sign-in opens the app shell. Products stays usable
            # without a licence, so the gate is the account, not the key.
            return bool(accounts.current())

        def _licensed(self) -> bool:
            # Everything that can touch the bot (plays, frames, commands)
            # requires an account with a verified, active licence.
            return bool(accounts.current() and accounts.licensed())

        def _auth_status(self) -> dict:
            from . import notify

            saved = accounts.saved_login()
            status = auth.status()
            licensed = self._licensed()
            if not licensed:
                # Never leak an old key/profile while the account is unlicensed
                # or its licence has lapsed.
                status = {
                    **status,
                    "plan": "",
                    "expires": "",
                    "time_left": "",
                    "license": "",
                }
            return {
                **status,
                "authenticated": self._signed_in(),
                "licensed": licensed,
                "account": accounts.current(),
                "accounts": accounts.count(),
                "auto": bool(saved),
                "auto_user": str(saved.get("username") or "") if saved else "",
                "event_log": str(notify.log_path()),
            }

        def do_GET(self) -> None:
            try:
                self._route_get()
            except Exception as exc:  # noqa: BLE001
                try:
                    self._json({"ok": False, "error": exc.__class__.__name__}, 500)
                except Exception:  # noqa: BLE001
                    pass

        def _route_get(self) -> None:
            if self.path in ("/", "/index.html"):
                self._file(_UI_DIR / "index.html")
            elif self.path.startswith("/assets/"):
                relative = self.path.split("?", 1)[0].lstrip("/")
                target = (_UI_DIR / relative).resolve()
                try:
                    target.relative_to(_UI_DIR.resolve())
                except ValueError:
                    self.send_error(404)
                    return
                self._file(target)
            elif self.path == "/api/auth":
                self._json({"ok": True, "auth": self._auth_status()})
            elif self.path.startswith("/api/frame"):
                if not self._licensed():
                    self.send_error(401)
                    return
                body = worker.frame()
                if not body:
                    self.send_response(204)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            elif self.path.startswith("/api/play/"):
                if not self._licensed():
                    self.send_error(401)
                    return
                from .paths import writable_dir

                folder = (writable_dir() / "plays").resolve()
                name = self.path.split("?", 1)[0].rsplit("/", 1)[-1]
                target = (folder / name).resolve()
                try:
                    target.relative_to(folder)
                except ValueError:
                    self.send_error(404)
                    return
                self._file(target)
            elif self.path == "/api/update":
                from . import updater

                self._json({"ok": True, **updater.status()})
            elif self.path == "/api/snapshot":
                if not self._signed_in():
                    self._json({
                        "auth": self._auth_status(),
                        "state": {},
                        "settings": {},
                        "logs": [],
                        "plays": 0,
                        "uptime": 0.0,
                    })
                    return
                payload = worker.snapshot()
                payload["auth"] = self._auth_status()
                from . import updater

                payload["update"] = updater.status()
                self._json(payload)
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            try:
                self._route_post()
            except Exception as exc:  # noqa: BLE001
                try:
                    self._json({"ok": False, "message": f"Server error: {exc.__class__.__name__}"}, 500)
                except Exception:  # noqa: BLE001
                    pass

        def _route_post(self) -> None:
            if self.path == "/api/auth/signup":
                body = self._body()
                username = str(body.get("username") or "")
                password = str(body.get("password") or "")
                result = accounts.register(
                    username,
                    password,
                    str(body.get("key") or ""),
                )
                if result.get("ok"):
                    if body.get("remember", True):
                        accounts.remember_login(username, password)
                    else:
                        accounts.forget_login()
                self._json({
                    "ok": result.get("ok", False),
                    "message": result.get("message", ""),
                    "auth": self._auth_status(),
                })
                return
            if self.path == "/api/auth/login":
                body = self._body()
                username = str(body.get("username") or "")
                password = str(body.get("password") or "")
                result = accounts.login(
                    username,
                    password,
                    str(body.get("key") or ""),
                )
                if result.get("ok"):
                    # "Remember me" is on by default so a fresh sign-in is
                    # enough to enable auto-login next launch.
                    if body.get("remember", True):
                        accounts.remember_login(username, password)
                    else:
                        accounts.forget_login()
                self._json({
                    "ok": result.get("ok", False),
                    "message": result.get("message", ""),
                    "auth": self._auth_status(),
                })
                return
            if self.path == "/api/auth/redeem":
                if not self._signed_in():
                    self._json({"ok": False, "message": "Sign in first."}, 401)
                    return
                body = self._body()
                result = accounts.redeem(str(body.get("key") or ""))
                self._json({
                    "ok": result.get("ok", False),
                    "message": result.get("message", ""),
                    "auth": self._auth_status(),
                })
                return
            if self.path == "/api/auth/auto":
                result = accounts.auto_login()
                self._json({
                    "ok": result.get("ok", False),
                    "message": result.get("message", ""),
                    "auto": result.get("auto", False),
                    "auth": self._auth_status(),
                })
                return
            if self.path == "/api/auth/logout":
                accounts.logout()
                self._json({"ok": True, "auth": self._auth_status()})
                return
            if self.path == "/api/update/check":
                from . import updater

                self._json({"ok": True, **updater.check(force=True)})
                return
            if self.path == "/api/update/apply":
                if not self._signed_in():
                    self._json({"ok": False, "error": "not authenticated"}, 401)
                    return
                from . import updater

                self._json({"ok": updater.apply_and_restart()})
                return
            if self.path == "/api/command":
                if not self._licensed():
                    self._json({"ok": False, "error": "licence required"}, 401)
                    return
                payload = self._body()
                result = worker.command(payload.get("cmd", ""), payload.get("payload") or {})
                self._json(result)
                return
            self.send_error(404)

    # A stale copy of the app can still own the default port. Walk forward
    # instead of failing to start, so the window always gets a live server.
    server = None
    for port in range(PORT, PORT + 12):
        try:
            server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
            break
        except OSError:
            continue
    if server is None:
        raise OSError(f"no free local port in {PORT}-{PORT + 11}")
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server

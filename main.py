"""Clash Royale reader and auto-player for MuMu Player over adb.

Launches the desktop UI by default:

    ClashRoyaleBot.exe

Console modes:

    ClashRoyaleBot.exe --headless      run the bot with logs in the terminal
    ClashRoyaleBot.exe --read          print every read, play nothing
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from bot.paths import resource, writable_dir

REQUIRED = (
    "card_embedder.onnx",
    "card_embeddings.npz",
    "elixir_digits.onnx",
    "timer_digits.onnx",
    "tower_hp_digits.onnx",
    "units_tiles.onnx",
)


def _prepare_console() -> None:
    """Windowed release: no console flash, but CLI modes still print/input.

    A GUI-subsystem exe gets no console of its own. When it is launched from a
    terminal we attach to that terminal for --read/--headless; when it is
    double-clicked there is nothing to attach to and the window stays clean.
    Without a terminal, stdout/stderr are pointed at a log file so stray
    prints can never crash the UI.
    """
    if os.name != "nt":
        return
    attached = False
    try:
        import ctypes

        attached = bool(ctypes.windll.kernel32.AttachConsole(-1))
    except Exception:  # noqa: BLE001
        attached = False
    if attached:
        try:
            sys.stdout = open("CONOUT$", "w", encoding="utf-8", buffering=1, errors="replace")
            sys.stderr = open("CONOUT$", "w", encoding="utf-8", buffering=1, errors="replace")
            sys.stdin = open("CONIN$", "r", encoding="utf-8", errors="replace")
            return
        except OSError:
            pass
    if sys.stdout is None or sys.stderr is None:
        try:
            log = open(writable_dir() / "crbot.log", "a", encoding="utf-8", buffering=1)
            sys.stdout = log
            sys.stderr = log
        except OSError:
            pass
    if sys.stdin is None:
        try:
            sys.stdin = open(os.devnull, "r", encoding="utf-8")
        except OSError:
            pass


def load_config() -> dict:
    local = writable_dir() / "config.json"
    path = local if local.is_file() else resource("config.json")
    return json.loads(path.read_text(encoding="utf-8"))


def check_models(cfg: dict) -> None:
    models = resource(cfg.get("models_dir", "models"))
    missing = [n for n in REQUIRED if not (models / n).is_file()]
    if missing:
        print(f"[fatal] missing models: {', '.join(missing)}", file=sys.stderr)
        print("        run tools/fetch_models.py", file=sys.stderr)
        raise SystemExit(1)


def run_ui() -> None:
    # The bot thread and the UI's HTTP threads share one interpreter. A small
    # switch interval lets the window answer clicks and redraws while the bot
    # is busy instead of stuttering behind it.
    try:
        sys.setswitchinterval(0.001)
    except (AttributeError, ValueError):
        pass
    from bot.accounts import AccountStore
    from bot.keyauth import KeyAuth
    from bot.runner import BotWorker
    from bot.server import PORT, make_server

    auth = KeyAuth()
    worker = BotWorker()
    accounts = AccountStore(auth=auth, logger=worker.log)
    # No silent auto-login: the account gate requires a username/password
    # sign-in. The stored licence key is still re-checked by the watchdog.
    auth.start_watchdog()
    server = make_server(worker, auth, accounts)
    from bot import updater

    updater.start_background()

    url = f"http://127.0.0.1:{server.server_address[1]}/"
    # Keep WebView2 on the GPU path: crisp text, 60fps scrolling and no
    # timer throttling while the window is unfocused.
    os.environ.setdefault(
        "WEBVIEW2_ADDITIONAL_BROWSER_ARGUMENTS",
        "--enable-gpu-rasterization --enable-zero-copy --enable-smooth-scrolling "
        "--disable-background-timer-throttling",
    )
    try:
        import webview

        window = webview.create_window(
            "CR BOT MADE BY SVJ",
            url,
            width=1120,
            height=720,
            min_size=(980, 620),
            background_color="#07080a",
        )
        webview.start()
    except Exception:
        import webbrowser

        webbrowser.open(url)
        print(f"[ui] serving at {url} - Ctrl+C to quit")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    finally:
        worker.stop()


def ensure_console_auth() -> None:
    """Headless modes use the same license as the UI."""
    from bot.keyauth import KeyAuth

    auth = KeyAuth()
    if auth.status()["remembered"] and auth.restore():
        return
    print("License required. Activate once in the desktop UI, or paste a key here.")
    try:
        key = input("License key: ").strip()
    except EOFError:
        raise SystemExit(1) from None
    result = auth.login(key)
    if not result.get("ok"):
        print(f"[auth] {result.get('message', 'license rejected')}", file=sys.stderr)
        raise SystemExit(1)
    print(f"[auth] {result.get('message', 'logged in')}")


def run_console(read_only: bool) -> None:
    from bot import settings as settings_mod
    from bot.input import Input
    from bot.policy import ScoringPolicy
    from bot.reader import LiveReader
    from bot.screen_consts import screenshot_to_device, tile_to_screenshot

    cfg = settings_mod.load()
    reader_cfg = {
        "adb": settings_mod.get_value(cfg, "connection.adb", "auto"),
        "device": settings_mod.get_value(cfg, "connection.device", None),
        "models_dir": "models",
        "card_db": "data/cards.json",
        "units_db": "data/units.json",
    }
    reader = LiveReader(reader_cfg)
    reader.apply_settings(cfg)
    policy = ScoringPolicy(reader.db, cfg)
    inp = Input(reader.screen.adb, reader.screen.device)
    device_size = reader.screen.size

    print(f"[ready] device={reader.screen.device} size={device_size}")
    print("[ready] deck is captured from the hand")

    tick = max(0.1, float(settings_mod.get_value(cfg, "session.tick_ms", 250)) / 1000)
    cooldown = float(settings_mod.get_value(cfg, "session.placement_cooldown", 0.35))

    last_place = 0.0
    while True:
        try:
            state = reader.tick()
        except Exception as exc:  # noqa: BLE001
            print(f"[tick] {exc}", file=sys.stderr)
            time.sleep(0.4)
            continue

        if read_only:
            print(json.dumps(state.summary(), ensure_ascii=False))
            time.sleep(tick)
            continue

        if not state.in_battle:
            time.sleep(0.5)
            continue

        action = policy.choose(state)
        now = time.monotonic()
        if action is None or now - last_place < cooldown:
            time.sleep(tick)
            continue

        hand = next((h for h in state.hand if h.slot == action.slot), None)
        if hand is None or hand.name is None:
            time.sleep(tick)
            continue

        cx, cy = screenshot_to_device(*hand.center, device_size)
        tx, ty = screenshot_to_device(*tile_to_screenshot(action.x, action.y), device_size)
        inp.tap(cx, cy)
        time.sleep(0.1)
        inp.tap(tx, ty)

        print(f"[play] {action} elixir={state.elixir}")
        last_place = now
        time.sleep(tick)


def main() -> None:
    _prepare_console()
    from bot import guard
    from bot import settings as settings_mod

    guard.enforce()

    parser = argparse.ArgumentParser(description="Clash Royale bot")
    parser.add_argument("--headless", action="store_true", help="terminal mode, auto-play")
    parser.add_argument("--read", action="store_true", help="terminal mode, observe only")
    args = parser.parse_args()

    cfg = settings_mod.load()
    check_models({
        "models_dir": "models",
    })

    if args.read:
        ensure_console_auth()
        run_console(read_only=True)
    elif args.headless:
        ensure_console_auth()
        run_console(read_only=False)
    else:
        run_ui()


if __name__ == "__main__":
    main()

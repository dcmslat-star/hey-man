"""Background worker: owns the reader, the policy, the device.

The UI edits settings through command(); live keys are pushed into the
running reader on every tick, restart keys are reported as such.
"""
from __future__ import annotations

import threading
import time
from collections import deque

from . import engines
from . import settings as settings_mod
from .engines import StrategyVariant
from .input import Input
from .modelstats import ModelStats, match_result
from .reader import LiveReader
from .screen_consts import screenshot_to_device, tile_to_screenshot


def _queue_mode(value) -> str:
    """Normalise the UI's queue mode names to the four the bot drives."""
    text = str(value or "1v1").strip().lower()
    if "2v2" in text:
        return "2v2"
    if "trophy" in text:
        return "trophy"
    if "rank" in text:
        return "ranked"
    return "1v1"


QUEUE_ORDER = ("1v1", "2v2", "ranked", "trophy")


def _queue_profiles(session: dict) -> dict:
    profiles = session.get("queues")
    return profiles if isinstance(profiles, dict) else {}


def _enabled_modes(session: dict) -> list[str]:
    """The mode tabs the user switched on, in the order they are queued."""
    profiles = _queue_profiles(session)
    modes = [
        mode for mode in QUEUE_ORDER
        if bool((profiles.get(mode) or {}).get("enabled"))
    ]
    if not modes:
        # A config from before per-mode tabs only has queue_mode.
        modes = [_queue_mode(session.get("queue_mode", "1v1"))]
    return modes


def _mode_delay(session: dict, mode: str) -> float:
    profile = _queue_profiles(session).get(mode) or {}
    try:
        return max(0.0, float(
            profile.get("delay", session.get("auto_queue_delay", 3.0))
        ))
    except (TypeError, ValueError):
        return 3.0


class BotWorker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._settings = settings_mod.load()

        self._reader: LiveReader | None = None
        self._policy: StrategyVariant | None = None
        # Which brain is actually behind _policy, versus the id requested in
        # settings. They differ when a selected engine is unavailable or its
        # session fails to load, and the UI must show the real one.
        self._model_requested = str(
            settings_mod.get_value(
                self._settings, "strategy.model", engines.DEFAULT_ENGINE
            )
        )
        self._model_active = ""
        self._model_error = ""
        self._input: Input | None = None
        self._device_size: tuple[int, int] = (720, 1280)

        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

        self._state: dict = {"status": "idle", "in_battle": False, "elixir": 0}
        self._logs: deque[str] = deque(maxlen=400)
        self._plays = 0
        self._t0 = time.monotonic()
        self._opp_logged = 0
        self._device_report: dict = {}
        self._last_launch = 0.0
        self._forced_resolution = False
        self._server: dict = {}
        self._server_key: tuple[str, int] | None = None
        self._net_busy = False
        self._last_net = 0.0
        # When the UI last asked for an overlay frame. Encoding a JPEG ten
        # times a second costs real CPU, so only do it while someone is
        # actually watching the Live view.
        self._frame_at = 0.0
        # Latest frame with the detection overlay (JPEG) for the Vision tab.
        self._esp_jpeg: bytes = b""
        self._esp_at = 0.0
        # Auto-queue: arm only after a real battle ends, never on startup.
        self._auto_arm = False
        self._auto_armed_at = 0.0
        self._auto_last_tap = 0.0
        self._was_in_battle = False
        self._last_ability = 0.0
        self._auto_last_kind = None
        self._auto_kind_since = 0.0
        self._auto_mode_ready = False
        # Match-result attribution. Tower HP is cached on every in-battle
        # frame because the lobby clears it as soon as the battle ends; the
        # model with the most plays gets the result if the user switched
        # brains mid-match.
        self._match_towers: dict[str, float] = {}
        self._match_play_models: dict[str, int] = {}
        self._match_result_done = False
        from .paths import writable_dir

        self._stats = ModelStats(writable_dir() / "model_stats.json")
        # Which mode the armed queue is for, and the rotation position
        # through the modes the user enabled.
        self._auto_mode = "1v1"
        self._queue_index = 0
        # How many times this cycle has tried to work the Game Modes sheet,
        # and how many times it has tapped the results screen.
        self._auto_mode_tries = 0
        self._auto_end_taps = 0
        # Auto-report the last opponent: one report per battle, a few
        # attempts because the game may need a moment to accept it.
        self._report_stage = "idle"
        self._report_at = 0.0
        self._report_attempts = 0
        self._report_taps = 0
        # A report flow that cannot reach the battle log (an unexpected popup,
        # a slow network) must not block the auto-queue for ever.
        self._report_deadline = 0.0
        # Card-cycle view: their hand/next/elixir guess plus one saved picture
        # per card they play (kept on disk and served to the Cycle tab).
        from .oppcycle import OpponentCycleTracker

        self._cycle = OpponentCycleTracker()
        self._play_shot = 0
        self._play_dir_at = 0.0
        # Plays whose picture could not be taken on the first try (the frame
        # or the spawn position was not ready). Retried for a few seconds so
        # every card they play gets one.
        self._pic_wait: list[dict] = []

    # ---- read surface ---------------------------------------------------

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def snapshot(self) -> dict:
        with self._lock:
            stats = self._stats.summary()
            payload = {
                "state": dict(self._state),
                "logs": list(self._logs)[-160:],
                "running": self.running,
                "plays": self._plays,
                # Session uptime: zero while stopped, and it restarts from
                # zero each time you press Start.
                "uptime": (
                    round(time.monotonic() - self._t0, 1)
                    if self.running
                    else 0.0
                ),
                "settings": self._settings,
                # The engine actually deciding right now, plus the id the user
                # asked for. They can differ when a learned file is missing or
                # its ONNX session fails; the UI shows the real one.
                "model": {
                    "requested": self._model_requested,
                    "active": self._model_active,
                    "ready": bool(self._model_active) and not self._model_error,
                    "error": self._model_error,
                },
                # The selectable combat engines for the Models card, ranked by
                # published win rate first and this PC's own win rate second.
                "engines": engines.catalog(stats),
                "model_stats": stats,
                "cards": self._card_names(),
                "restart_keys": list(settings_mod.RESTART_KEYS),
                "device": self._device_report,
                "server": dict(self._server),
            }
        # The opponent's elixir keeps regenerating between frames, so read it
        # fresh for every snapshot: the Cycle tab then climbs smoothly instead
        # of jumping once per capture.
        reader = self._reader
        state = payload.get("state") or {}
        if reader is not None and state.get("in_battle"):
            live = reader.oppdeck.peek_elixir()
            state["enemy_elixir"] = live
            cycle = dict(state.get("cycle") or {})
            if cycle:
                cycle["elixir"] = live
                cycle["elixir_rate"] = reader.oppdeck.elixir_rate()
                state["cycle"] = cycle
        return payload

    def frame(self) -> bytes:
        """Latest overlay JPEG, or empty bytes before the first frame."""
        with self._lock:
            self._frame_at = time.monotonic()
            return self._esp_jpeg

    def _card_names(self) -> list[str]:
        if self._reader is not None:
            return self._reader.db.names()
        try:
            from .cards import CardDB
            from .paths import resource

            return CardDB(resource("data", "cards.json")).names()
        except Exception:
            return []

    # ---- commands -------------------------------------------------------

    def command(self, cmd: str, payload: dict | None = None) -> dict:
        payload = payload or {}
        if cmd == "start":
            self.start()
            return {"ok": True}
        if cmd == "stop":
            self.stop()
            return {"ok": True}
        if cmd == "set":
            return self._set_setting(payload.get("key", ""), payload.get("value"))
        if cmd == "save":
            path = settings_mod.save(self._settings)
            self.log(f"settings saved to {path}")
            return {"ok": True}
        if cmd == "config-list":
            return {"ok": True, "configs": settings_mod.list_configs()}
        if cmd == "config-save":
            try:
                saved = settings_mod.save_config(
                    str(payload.get("name") or ""), self._settings
                )
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            self.log(f"config saved: {saved['name']}")
            return {
                "ok": True,
                "name": saved["name"],
                "configs": settings_mod.list_configs(),
            }
        if cmd == "config-renew":
            name = str(payload.get("name") or "")
            try:
                renewed = settings_mod.renew_config(name, self._settings)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            self.log(f"config renewed: {renewed['name']}")
            return {
                "ok": True,
                "name": renewed["name"],
                "configs": settings_mod.list_configs(),
            }
        if cmd == "config-load":
            name = str(payload.get("name") or "")
            try:
                loaded = settings_mod.load_config(name)
            except ValueError as exc:
                return {"ok": False, "error": str(exc)}
            with self._lock:
                self._settings = loaded
            settings_mod.save(self._settings)
            if self._reader is not None:
                self._reader.apply_settings(self._settings)
            if self._policy is not None:
                self._policy.update_settings(self._settings)
            self.log(f"config loaded: {name}")
            return {
                "ok": True,
                "settings": self._settings,
                "configs": settings_mod.list_configs(),
                "restart": self.running,
            }
        if cmd == "config-delete":
            name = str(payload.get("name") or "")
            if not settings_mod.delete_config(name):
                return {"ok": False, "error": "configuration not found"}
            self.log(f"config deleted: {name}")
            return {"ok": True, "configs": settings_mod.list_configs()}
        if cmd == "test-connection":
            return self._test_connection()
        if cmd == "discover":
            return self._discover()
        if cmd == "launch-game":
            return self._launch_game()
        if cmd == "clear-log":
            with self._lock:
                self._logs.clear()
            return {"ok": True}
        if cmd == "set-mode":
            if self._reader is None or self._input is None:
                return {"ok": False, "error": "session not running"}
            mode = _queue_mode(payload.get("mode"))
            ok = self._select_mode(self._reader, mode)
            return {"ok": ok, "mode": mode}
        if cmd == "test-report":
            if self._reader is None or self._input is None:
                return {"ok": False, "error": "session not running"}
            if self._state.get("in_battle"):
                return {"ok": False, "error": "in battle"}
            self._report_stage = "start"
            self._report_at = 0.0
            self._report_attempts = 0
            self._report_taps = 0
            self._report_deadline = time.monotonic() + 45.0
            self.log("auto-report: manual test")
            return {"ok": True}
        if cmd == "welcome":
            try:
                from . import overlay

                ok = overlay.welcome()
                if ok:
                    self.log("welcome animation replayed")
                return {"ok": ok}
            except Exception as exc:  # noqa: BLE001
                return {"ok": False, "error": str(exc)}
        if cmd == "deck-reset":
            if self._reader is None:
                return {"ok": False, "error": "session not running"}
            self._reader.reset_deck()
            self.log("deck reset: recapturing from the hand")
            return {"ok": True}
        return {"ok": False, "error": f"unknown command {cmd}"}

    def _install_model(self, model: str | None = None) -> dict:
        """Build the requested engine and record which one actually runs.

        The UI's Models card must show the engine that is really deciding, not
        the id the user clicked: a learned file can be missing or its ONNX
        session can fail, and a ``soon`` id falls back. In that case we keep
        the safe default and report the reason instead of lying about it.
        """
        requested = str(
            model
            or settings_mod.get_value(
                self._settings, "strategy.model", engines.DEFAULT_ENGINE
            )
        )
        self._model_requested = requested
        db = self._reader.db if self._reader is not None else None
        if db is None:
            try:
                from .cards import CardDB
                from .paths import resource

                db = CardDB(resource("data", "cards.json"))
            except Exception as exc:  # noqa: BLE001
                self._model_error = f"card database unavailable: {exc}"
                return {
                    "requested": requested,
                    "active": self._model_active or engines.DEFAULT_ENGINE,
                    "ready": False,
                    "error": self._model_error,
                }
        policy = engines.create(requested, db, self._settings)
        spec = engines.get(requested)
        error = str(getattr(policy, "error", "") or "")
        if engines.installed_id(policy) != spec.id:
            error = error or f"{spec.name} is not available in this build"
        if error and spec.id != engines.DEFAULT_ENGINE:
            # Never leave the bot running on a brain that cannot decide.
            policy = engines.create(engines.DEFAULT_ENGINE, db, self._settings)
            spec = engines.get(engines.DEFAULT_ENGINE)
        self._policy = policy
        self._model_active = engines.installed_id(policy)
        self._model_error = error
        suffix = f" - {error}" if error else ""
        self.log(f"combat model: {spec.name} ({self._model_active}){suffix}")
        return {
            "requested": requested,
            "active": self._model_active,
            "ready": not error,
            "error": error,
        }

    def _set_setting(self, key: str, value) -> dict:
        if not key:
            return {"ok": False, "error": "missing key"}
        settings_mod.set_value(self._settings, key, value)
        # Every option the UI changes is written to config.json immediately, so
        # it is still selected the next time the app launches.
        try:
            settings_mod.save(self._settings)
        except OSError as exc:
            self.log(f"could not save settings: {exc}")
        restart = key in settings_mod.RESTART_KEYS
        if self._reader is not None and not restart:
            self._reader.apply_settings(self._settings)
        if key == "strategy.model":
            # Swapping the brain is live: build the new policy now so the
            # next decision uses it, without restarting the session. The
            # result reports the engine that really got installed.
            result = self._install_model()
            return {"ok": True, "restart": False, **result}
        if self._policy is not None and not restart:
            self._policy.update_settings(self._settings)
        return {"ok": True, "restart": restart}

    def _test_connection(self) -> dict:
        return self._discover()

    def _discover(self) -> dict:
        from . import device

        try:
            found = device.discover()
        except Exception as exc:  # noqa: BLE001
            self._device_report = {"error": str(exc)}
            return {"ok": False, "error": str(exc), "devices": []}

        report = [
            {
                "emulator": d.emulator,
                "serial": d.serial,
                "model": d.model,
                "android": d.android,
                "resolution": list(d.resolution),
                "installed": d.package_installed,
                "running": d.package_running,
            }
            for d in found
        ]
        self._device_report = {"devices": report}
        if not report:
            self.log("no emulator answered")
            return {"ok": False, "error": "no emulator found", "devices": []}
        for item in report:
            self.log(f"found {item['emulator']} {item['serial']} game={'yes' if item['installed'] else 'no'}")
        return {"ok": True, "devices": report}

    def _launch_game(self) -> dict:
        from . import device

        adb = settings_mod.get_value(self._settings, "connection.adb", "auto")
        serial = settings_mod.get_value(self._settings, "connection.device", None)
        adb_path = device.find_adbs()[0].adb if adb in ("auto", None, "") else str(adb)
        if adb in ("auto", None, ""):
            found = device.discover()
            if not found:
                return {"ok": False, "error": "no emulator found"}
            adb_path = found[0].adb
            serial = serial or found[0].serial
        ok = device.launch_game(adb_path, serial or "127.0.0.1:16384")
        self.log("launch Clash Royale: ok" if ok else "launch Clash Royale: failed")
        return {"ok": ok}

    def _resolve_device(self) -> tuple[str, str]:
        """(adb path, serial) for the configured or first working emulator."""
        from . import device

        adb = settings_mod.get_value(self._settings, "connection.adb", "auto")
        wanted = settings_mod.get_value(self._settings, "connection.device", None)
        if adb not in ("auto", None, "") and wanted:
            return str(adb), str(wanted)
        for candidate in device.find_adbs():
            serial = device.connect_candidate(candidate)
            if serial is None:
                continue
            if wanted and serial != wanted:
                continue
            info = device.describe(serial, candidate.adb)
            self._device_report = {
                "devices": [{
                    "emulator": candidate.name,
                    "serial": serial,
                    "model": info.model,
                    "android": info.android,
                    "resolution": list(info.resolution),
                    "installed": info.package_installed,
                    "running": info.package_running,
                }]
            }
            return candidate.adb, serial
        raise RuntimeError("no emulator answered; is it running with ADB enabled?")

    # ---- logging --------------------------------------------------------

    def log(self, line: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        with self._lock:
            self._logs.append(f"{stamp} {line}")

    # ---- lifecycle ------------------------------------------------------

    def start(self) -> None:
        if self.running:
            return
        self._stop.clear()
        # Uptime counts this session, not how long the app window has been
        # open, so the Session card starts at zero when you press Start.
        self._t0 = time.monotonic()
        self._thread = threading.Thread(target=self._run, name="bot", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
        self._thread = None
        self._reader = None
        # The emulator is forced to the models' 720x1280 while playing;
        # give the user their own resolution back when we stop.
        if self._forced_resolution and self._adb and self._serial:
            try:
                from . import device as device_mod

                device_mod.reset_resolution(self._adb, self._serial)
                self.log("resolution restored to the emulator's own")
            except Exception:  # noqa: BLE001
                pass
            self._forced_resolution = False
        # The welcome greeting belongs to launch, never to stopping: cut any
        # animation still on screen and silence its chime.
        try:
            from . import overlay

            overlay.dismiss()
        except Exception:  # noqa: BLE001
            pass
        self._set_status("stopped")
        with self._lock:
            self._server = {}
        self._server_key = None
        self.log("session stopped")

    def _set_status(self, status: str, **extra) -> None:
        with self._lock:
            self._state = {"status": status, **extra}

    def _run(self) -> None:
        # Keep the bot thread one notch below normal priority: the desktop UI
        # shares this process, and the window must stay fluid while the bot
        # screenshots and runs its models. Sixteen cores means the bot loses
        # no throughput from this.
        try:
            import ctypes

            ctypes.windll.kernel32.SetThreadPriority(
                ctypes.windll.kernel32.GetCurrentThread(), -1  # below normal
            )
        except Exception:  # noqa: BLE001 - priority is a nicety, never fatal
            pass
        self._set_status("starting")
        self.log("starting session")
        try:
            adb_path, serial = self._resolve_device()
        except Exception as exc:  # noqa: BLE001
            self._set_status("error", error=str(exc))
            self.log(f"device: {exc}")
            return

        from . import device as device_mod

        info = device_mod.describe(serial, adb_path)
        self._adb, self._serial = adb_path, serial
        self.log(f"device {info.emulator or 'adb'} {serial} {info.resolution}")

        if not info.package_installed:
            msg = "Clash Royale is not installed on this device"
            self._set_status("error", error=msg)
            self.log(msg)
            return

        if not info.package_running and settings_mod.get_value(self._settings, "connection.auto_launch", True):
            self.log("Clash Royale not focused, launching")
            device_mod.launch_game(adb_path, serial)
            time.sleep(3.0)

        if settings_mod.get_value(self._settings, "connection.match_resolution", True):
            if info.resolution != (720, 1280):
                self.log(f"resolution {info.resolution} -> 720x1280 for the models")
                device_mod.set_resolution(adb_path, serial, 720, 1280)
                self._forced_resolution = True
                time.sleep(1.5)

        cfg = {
            "adb": adb_path,
            "device": serial,
            "models_dir": "models",
            "card_db": "data/cards.json",
            "units_db": "data/units.json",
        }

        try:
            reader = LiveReader(cfg)
            reader.apply_settings(self._settings)
            self._reader = reader
            self._install_model()
            self._input = Input(reader.screen.adb, reader.screen.device)
            self._device_size = reader.screen.size
        except Exception as exc:  # noqa: BLE001
            self._set_status("error", error=str(exc))
            self.log(f"startup failed: {exc}")
            return

        self._set_status("running")
        self.log(f"device {reader.screen.device} {self._device_size}")
        self.log("deck will be captured from the hand")
        # Always greet on launch: one glowing card over the emulator, with its
        # chime. It is cancelled by stop() so it can never linger.
        try:
            from . import overlay

            if overlay.welcome():
                self.log("welcome animation shown over the emulator")
        except Exception as exc:  # noqa: BLE001
            self.log(f"welcome animation unavailable: {exc}")

        last_place = 0.0
        last_guard = time.monotonic()
        while not self._stop.is_set():
            from . import guard

            if time.monotonic() - last_guard > 30.0:
                last_guard = time.monotonic()
                reason = guard.check()
                if reason:
                    self.log(f"protection stopped the session: {reason}")
                    self._set_status("blocked", error=reason)
                    self._stop.set()
                    break

            session = self._settings.get("session", {})
            try:
                state = reader.tick()
            except Exception as exc:  # noqa: BLE001
                self.log(f"tick error: {exc}")
                time.sleep(0.5)
                continue

            self._publish(state)
            self._update_esp(state)

            if state.in_battle:
                self._maybe_hero_ability(state)
                self._maybe_scan_network()
            elif self._server:
                with self._lock:
                    self._server = {}
                self._server_key = None

            plays = state.opponent_plays or []
            if len(plays) < self._opp_logged:
                self._opp_logged = 0
            if state.in_battle and not self._was_in_battle:
                # A new match: its own cycle, its own pictures.
                self._cycle.reset()
                self._match_towers = {}
                self._match_play_models = {}
                self._match_result_done = False
                self._clear_play_shots()
                self._pic_wait = []
            for play in plays[self._opp_logged:]:
                if not self._capture_play(play):
                    self._pic_wait.append(play)
                after = play.get("after")
                self.log(
                    f"opponent plays {play['card']} ({play['cost']})"
                    + (f" -> elixir ~{after}" if after is not None
                       else " (not paid by the estimate)")
                )
            self._opp_logged = len(plays)
            if self._pic_wait:
                # The first frame after a play can be mid-transition; retry
                # for a few seconds so no card is left without its picture.
                still: list[dict] = []
                now_pic = time.monotonic()
                for play in self._pic_wait:
                    if play.get("img"):
                        continue
                    if now_pic - float(play.get("born") or now_pic) > 6.0:
                        continue
                    if not self._capture_play(play):
                        still.append(play)
                self._pic_wait = still[-8:]

            # Auto-queue: arm only once a real battle has ended, then tap
            # through the results screen and the lobby's Battle button until
            # the next match starts. It never queues on startup.
            auto_queue = bool(session.get("auto_queue", True))
            auto_report = bool(session.get("auto_report", False))
            report_count = int(session.get("report_count", 1) or 0)
            battle_ended = self._was_in_battle and not state.in_battle
            if state.in_battle:
                self._cache_towers(state)
                if self._auto_arm:
                    self.log("auto-queue: next match started")
                    # Move to the next enabled mode tab for the match after
                    # this one.
                    modes = _enabled_modes(session)
                    self._queue_index = (self._queue_index + 1) % len(modes)
                self._auto_arm = False
                self._auto_mode_ready = False
                self._report_stage = "idle"
            elif battle_ended:
                self._record_match_result()
                if auto_report and report_count > 0:
                    # Report first, then queue: both need the lobby and the
                    # report flow opens and closes its own popups.
                    self._report_stage = "start"
                    self._report_at = time.monotonic()
                    self._report_attempts = 0
                    self._report_taps = 0
                    self._report_deadline = time.monotonic() + 45.0
                    self.log("auto-report: last match ended, checking for a loss")
                elif auto_queue:
                    self._arm_queue(session)
            self._was_in_battle = state.in_battle
            if self._report_stage != "idle" and not state.in_battle:
                if self._report_step(reader):
                    self._report_stage = "idle"
                    if auto_queue:
                        self._arm_queue(session)
            elif auto_queue and self._auto_arm and not state.in_battle:
                self._auto_queue_step(reader)

            if not state.in_battle and settings_mod.get_value(
                self._settings, "connection.auto_launch", True
            ):
                now_l = time.monotonic()
                if now_l - self._last_launch > 10.0:
                    self._last_launch = now_l
                    try:
                        if not device_mod.in_game(self._adb, self._serial):
                            device_mod.launch_game(self._adb, self._serial)
                            self.log("Clash Royale not in foreground, relaunching")
                    except Exception:
                        pass

            if session.get("auto_play") and state.in_battle:
                assert self._policy is not None
                self._policy.update_settings(self._settings)
                action = self._policy.choose(state)
                now = time.monotonic()
                # Cap the gap between plays: a saved config with a large
                # cooldown is what made the bot answer a wall-breaker rush
                # after the tower had already been hit. The loop itself is
                # capture-bound, so this costs nothing.
                cooldown = max(0.12, min(0.30, float(
                    session.get("placement_cooldown", 0.25)
                )))
                if action is not None and now - last_place >= cooldown:
                    hand = next((h for h in state.hand if h.slot == action.slot), None)
                    if hand is not None and hand.name:
                        self._play(hand, action, state)
                        last_place = now

            # Idle a moment so the loop does not spin, but never let a saved
            # tick_ms add latency on top of the capture: screenshots already
            # take ~300 ms.
            time.sleep(max(0.01, min(0.03, float(
                session.get("tick_ms", 20)
            ) / 1000.0)))

    def _cache_towers(self, state) -> None:
        """Remember readable tower HP for the end-of-match result."""
        towers = getattr(state, "tower_hp", None) or {}
        for key, value in towers.items():
            try:
                hp = float(value)
            except (TypeError, ValueError):
                continue
            # -1 means "could not read", not rubble. Never let a bad frame
            # erase a tower we already saw destroyed (or alive).
            if hp >= 0:
                self._match_towers[str(key)] = hp

    def _record_match_result(self) -> None:
        """Attribute this match to the model that made most of the plays."""
        if self._match_result_done:
            return
        self._match_result_done = True
        result = match_result(self._match_towers)
        if result is None:
            self.log("match result: towers unreadable, win rate unchanged")
            return
        model = self._model_active or engines.DEFAULT_ENGINE
        if self._match_play_models:
            model = max(
                self._match_play_models.items(), key=lambda item: item[1]
            )[0]
        self._stats.record(model, result)
        self.log(
            f"match result: {result} · {model} · local win rate updated"
        )

    def _play(self, hand, action, state=None) -> None:
        assert self._input is not None
        cx, cy = screenshot_to_device(*hand.center, self._device_size)
        tx, ty = screenshot_to_device(*tile_to_screenshot(action.x, action.y), self._device_size)
        self._input.tap(cx, cy)
        # Let the game register the selection before placing; a spell is
        # cast by tapping its target, exactly like a troop.
        time.sleep(0.05)
        self._input.tap(tx, ty)
        self._plays += 1
        # Stamp the active brain on every play line. Reviews and match logs
        # then always know which model made a decision, even when the user
        # swaps models mid-match.
        model = self._model_active or engines.DEFAULT_ENGINE
        self._match_play_models[model] = self._match_play_models.get(model, 0) + 1
        if state is not None:
            enemy = float(getattr(state, "enemy_elixir", 0.0) or 0.0)
            self.log(
                f"play {action} elixir={state.elixir} enemy~{enemy:.1f} model={model}"
            )
        else:
            self.log(f"play {action} model={model}")

    def _maybe_hero_ability(self, state) -> None:
        """Fire a deployed hero's ability at the right moment.

        Bowler's hero form throws his ball when he's wide open at the
        bridge (no enemy troops ahead; buildings don't count). Other heroes
        use their ability when an enemy is close. Either way the button
        must actually be lit, so a blind tap never happens.
        """
        if not settings_mod.get_value(self._settings, "strategy.hero_ability", True):
            return
        if state.elixir < 1 or self._input is None:
            return
        now = time.monotonic()
        if now - self._last_ability < 2.0:
            return
        from . import hero

        situation = hero.ability_situation(
            state.allies,
            state.enemies,
            state.elixir,
            getattr(state, "enemy_elixir", 0.0),
        )
        if situation is None:
            # Not a 50/50 fight: a clearly won push, a lost defence or an
            # empty arena keeps the ability (and its elixir) in reserve.
            return
        bowler = (
            hero.bowler_ability_ready(state.allies, state.enemies)
            if situation == "attack" else None
        )
        ally = bowler or hero.hero_in_range(state.allies, state.enemies)
        if ally is None:
            deployed = hero.hero_deployed(state.allies)
            if deployed is not None and (
                situation == "defend"
                or float(getattr(deployed, "y", 0) or 0) >= 12.0
            ):
                ally = deployed
        if ally is None:
            return
        shot = getattr(self._reader, "last_shot", None)
        point = hero.ability_point(shot) if shot is not None else None
        if point is None:
            return
        dx, dy = screenshot_to_device(point[0], point[1], self._device_size)
        self._input.tap(dx, dy)
        self._last_ability = now
        self.log(
            f"bowler ball ability activated ({situation})"
            if bowler is not None
            else f"hero ability activated ({situation})"
        )

    def _arm_queue(self, session: dict) -> None:
        """Arm the next queue for the next enabled mode tab."""
        modes = _enabled_modes(session)
        self._auto_mode = modes[self._queue_index % len(modes)]
        self._auto_arm = True
        self._auto_armed_at = time.monotonic()
        self._auto_last_tap = 0.0
        self._auto_mode_ready = False
        self._auto_mode_tries = 0
        self._auto_end_taps = 0
        self._auto_last_kind = None
        self.log(f"auto-queue armed for {self._auto_mode}")

    def _auto_queue_step(self, reader) -> None:
        """Tap through the results/lobby screens to start the next match.

        The armed mode is selected in the game's Game Modes sheet first (1v1,
        2v2, Ranked or Trophy Road), then Battle is pressed, so the queue
        really plays the mode the user picked for this tab.
        """
        session = self._settings.get("session", {})
        now = time.monotonic()
        mode = self._auto_mode
        delay = _mode_delay(session, mode)
        # The timer: wait this long after the match ends before leaving the
        # results screen and queueing again.
        if now - self._auto_armed_at < delay:
            return
        if now - self._auto_last_tap < 1.8:
            return
        if now - self._auto_armed_at > 150.0:
            self._auto_arm = False
            self.log("auto-queue: giving up for now")
            return
        shot = getattr(reader, "last_shot", None)
        if shot is None or self._input is None:
            return
        from . import screens

        kind = screens.classify(shot)
        if kind == screens.BATTLE:
            self._auto_arm = False
            self._auto_mode_ready = False
            return
        if kind != self._auto_last_kind:
            self._auto_last_kind = kind
            self._auto_kind_since = now

        if kind == screens.END:
            # Take OK, not a rematch: a rematch would replay the mode this
            # match was in and skip the mode armed for this cycle. If OK does
            # nothing twice, fall back to whatever button is there.
            x, y = screens.end_tap_point(shot, allow_rematch=self._auto_end_taps >= 2)
            self._auto_end_taps += 1
        elif kind == screens.SEARCHING:
            # Already matchmaking: leave it alone.
            return
        elif kind == screens.PARTY:
            if mode == "2v2":
                x, y = screens.party_quick_match_point()
            else:
                # The game is still set to 2v2 but the user picked another
                # mode: back out and re-select next cycle.
                x, y = screens.party_close_point()
                self._auto_mode_ready = False
        elif kind == screens.REWARD:
            x, y = screens.reward_tap_point()
        elif kind == screens.MODES:
            # A previous attempt left the picker open: finish selecting
            # instead of tapping through it.
            if not self._auto_mode_ready:
                self._auto_mode_ready = self._select_mode(reader, mode)
            self._auto_last_tap = time.monotonic()
            return
        elif kind == screens.LOBBY:
            if not self._auto_mode_ready:
                if self._auto_mode_tries >= 3:
                    # The picker would not cooperate: queue the mode the game
                    # is already on rather than sitting in the lobby forever.
                    self._auto_mode_ready = True
                    self.log(
                        f"auto-queue: could not select {mode}, "
                        "queueing the current mode"
                    )
                else:
                    # One mode-setup pass per queue cycle. It is deliberately
                    # outside the tap throttle: it drives the UI itself.
                    self._auto_mode_tries += 1
                    self._auto_mode_ready = self._select_mode(reader, mode)
                    if self._auto_mode_ready:
                        self._auto_mode_tries = 0
                self._auto_last_tap = time.monotonic()
                return
            action = screens.lobby_action(shot)
            if action == "join":
                # A paid/free event entry: never spend gems automatically.
                self._auto_arm = False
                self.log("auto-queue: lobby shows a Join event, not queueing")
                return
            x, y = screens.lobby_battle_point(shot)
        elif now - self._auto_kind_since > 2.5:
            # Something we don't recognise (a chest or reward overlay):
            # tap through it so the next Battle can be queued.
            x, y = screens.reward_tap_point()
        else:
            return
        dx, dy = screenshot_to_device(x, y, self._device_size)
        self._input.tap(dx, dy)
        self._auto_last_tap = now
        self.log(f"auto-queue: tapped {kind}")

    # ---- auto report ----------------------------------------------------

    def _close_report(self, reader) -> None:
        """Back out to the lobby after a report attempt.

        Android BACK is only safe away from the lobby: the lobby turns BACK
        into the game's "Exit Clash Royale?" dialog. Results and reward
        screens are therefore dismissed with their own buttons, and the lobby
        is recognised before every key press.
        """
        from . import screens

        if self._input is None:
            self._report_stage = "idle"
            return
        for _ in range(5):
            shot = self._fresh_shot(reader)
            kind = screens.classify(shot)
            if kind == screens.LOBBY:
                break
            if kind == screens.END:
                # Never Play Again here: the report is done and the next
                # match belongs to the auto-queue.
                self._tap_at(*screens.end_tap_point(shot, allow_rematch=False))
                time.sleep(1.2)
                continue
            if kind == screens.REWARD:
                self._tap_at(*screens.reward_tap_point())
                time.sleep(0.9)
                continue
            if kind == screens.MODES:
                self._tap_at(*screens.MODES_CLOSE_POINT)
                time.sleep(0.9)
                continue
            self._input.key(4)
            time.sleep(0.7)
        self._report_stage = "idle"

    def _report_step(self, reader) -> bool:
        """Leave the match and report the opponent, only after a loss.

        The results screen is left with its own OK button (never Play Again,
        which would start a new match before the report), then the newest
        battle-log entry is checked for DEFEAT. A win, or a log that cannot be
        checked, is skipped and the flow closes itself. Returns True when the
        flow is over.
        """
        from . import screens

        if self._input is None:
            self._report_stage = "idle"
            return True
        now = time.monotonic()
        if now - self._report_at < 0.7:
            return False
        self._report_at = now
        if now > self._report_deadline:
            self.log("auto-report: gave up waiting for the report screens")
            self._close_report(reader)
            return True
        stage = self._report_stage
        shot = self._fresh_shot(reader)
        kind = screens.classify(shot)

        if stage == "start":
            if kind == screens.END:
                self._tap_at(*screens.end_tap_point(shot, allow_rematch=False))
                self.log("auto-report: left the results screen")
            elif kind == screens.REWARD:
                self._tap_at(*screens.reward_tap_point())
            elif kind == screens.PARTY:
                self._input.key(4)
            elif kind == screens.MODES:
                self._tap_at(*screens.MODES_CLOSE_POINT)
            elif kind == screens.LOBBY:
                self._report_taps = 0
                self._report_stage = "menu"
                self.log("auto-report: back in the lobby, opening the battle log")
            else:
                # A popup from the end of the match. BACK closes those and the
                # lobby itself was ruled out above.
                self._report_taps += 1
                if self._report_taps >= 3:
                    self._report_taps = 0
                    self._input.key(4)
            return False

        if stage == "menu":
            # Stage "start" has just confirmed the lobby, so a single tap on
            # the hamburger opens the menu; another tap here would close it.
            self._tap_at(*screens.MENU_POINT)
            self._report_stage = "menu_open"
            return False

        if stage == "menu_open":
            self._tap_at(*screens.BATTLE_LOG_POINT)
            self._report_stage = "log"
            self._report_taps = 0
            self.log("auto-report: opened the battle log")
            return False

        if stage == "log":
            if screens.is_defeat(shot):
                self.log("auto-report: defeat confirmed, opening the opponent")
                self._tap_at(*screens.BATTLE_LOG_INFO_POINT)
                self._report_stage = "profile"
                self._report_taps = 0
                return False
            if kind == screens.LOBBY:
                # The hamburger or the log row did not register: start over
                # from the lobby instead of tapping blind.
                self._report_taps += 1
                if self._report_taps > 3:
                    self.log("auto-report: battle log did not open, skipping")
                    self._close_report(reader)
                    return True
                self._report_stage = "menu"
                return False
            self._report_taps += 1
            if self._report_taps >= 4:
                self.log("auto-report: last match was not a loss, skipping")
                self._close_report(reader)
                return True
            return False

        if stage == "profile":
            # Battle details are open: the opponent's profile is the right
            # half's player banner.
            self._tap_at(*screens.REPORT_PROFILE_POINT)
            self._report_stage = "their_profile"
            return False

        if stage == "their_profile":
            # On their profile, the report route starts at the cogwheel
            # under their name (Supercell's documented path).
            self._tap_at(*screens.REPORT_GEAR_POINT)
            self._report_stage = "menu_item"
            self.log("auto-report: opened the opponent's profile")
            return False

        if stage == "menu_item":
            self._tap_at(*screens.REPORT_MENU_POINT)
            self._report_stage = "reason"
            return False

        if stage == "reason":
            reason = str(
                settings_mod.get_value(
                    self._settings, "session.report_reason", "Inappropriate Name"
                )
            )
            self._tap_at(*screens.report_reason_point(reason))
            self._report_stage = "confirm"
            return False

        if stage == "confirm":
            self._tap_at(*screens.REPORT_CONFIRM_POINT)
            self._report_attempts += 1
            count = int(
                settings_mod.get_value(self._settings, "session.report_count", 1) or 1
            )
            if self._report_attempts < max(1, count):
                # The game only accepts one report per player, but a repeat
                # pass costs nothing: if the first dialog failed to open the
                # second one can still go through.
                self._close_report(reader)
                self._report_stage = "start"
                self._report_at = time.monotonic() + 1.0
                self.log(f"auto-report: attempt {self._report_attempts} done")
                return False
            self.log("auto-report: reported the player from our last loss")
            self._close_report(reader)
            return True

        self._report_stage = "idle"
        return True

    def _tap_at(self, x: float, y: float) -> None:
        if self._input is None:
            return
        dx, dy = screenshot_to_device(x, y, self._device_size)
        self._input.tap(dx, dy)

    def _drag_at(self, ax: float, ay: float, bx: float, by: float) -> None:
        if self._input is None:
            return
        x1, y1 = screenshot_to_device(ax, ay, self._device_size)
        x2, y2 = screenshot_to_device(bx, by, self._device_size)
        self._input.drag(x1, y1, x2, y2, 650)

    def _fresh_shot(self, reader):
        from .screen_consts import to_canonical

        return to_canonical(reader.screen.capture())

    def _select_mode(self, reader, mode: str) -> bool:
        """Open the game's Game Modes sheet and choose `mode`.

        The crest right of Battle opens the sheet, which always starts at the
        top. Rows move as events come and go, so each mode row is found by
        matching its own icon and the list is scrolled a step at a time until
        that icon is tappable. A row tap only counts when the sheet actually
        closes, so a tap swallowed by the slide animation is retried instead
        of leaving the bot stuck on the picker.
        """
        from . import screens

        if self._input is None:
            return False
        shot = self._fresh_shot(reader)
        if shot is None:
            return False

        kind = screens.classify(shot)
        if kind == screens.END:
            self._tap_at(*screens.end_tap_point(shot))
            time.sleep(1.4)
            shot = self._fresh_shot(reader)
        elif kind == screens.REWARD:
            self._tap_at(*screens.reward_tap_point())
            time.sleep(1.2)
            shot = self._fresh_shot(reader)
        if shot is None:
            return False

        # Open the sheet. The crest ignores taps while the lobby is still
        # animating in, so try it a few times before giving up.
        for _attempt in range(3):
            if screens.is_modes_sheet(shot):
                break
            if screens.classify(shot) != screens.LOBBY:
                break
            self._tap_at(*screens.lobby_mode_point(shot))
            time.sleep(1.3)
            shot = self._fresh_shot(reader)
            if shot is None:
                return False
        if not screens.is_modes_sheet(shot):
            self.log(f"auto-queue: could not open Game Modes, keeping {mode}")
            return False

        for _step in range(screens.MODES_SCROLL_STEPS):
            point = screens.modes_row_point(shot, mode)
            if point is not None:
                for _attempt in range(3):
                    self._tap_at(*point)
                    time.sleep(1.3)
                    after = self._fresh_shot(reader)
                    if after is None or not screens.is_modes_sheet(after):
                        self.log(f"auto-queue: selected {mode}")
                        return True
                    shot = after
                    point = screens.modes_row_point(shot, mode)
                    if point is None:
                        break
                if point is not None:
                    break
            # Bring the next rows up. The sheet opens at the top, so this
            # only ever scrolls forwards.
            self._drag_at(*screens.MODES_SCROLL_POINT, *screens.MODES_SCROLL_TO)
            time.sleep(0.9)
            shot = self._fresh_shot(reader)
            if shot is None or not screens.is_modes_sheet(shot):
                self.log(f"auto-queue: Game Modes closed while scrolling to {mode}")
                return False

        self.log(f"auto-queue: {mode} row not found")
        # Close the sheet from its own chevron. Never use Android BACK here:
        # on the lobby it raises the "Exit Clash Royale?" dialog.
        shot = self._fresh_shot(reader)
        if shot is not None and screens.is_modes_sheet(shot):
            self._tap_at(*screens.MODES_CLOSE_POINT)
            time.sleep(1.0)
        return False

    def _maybe_scan_network(self) -> None:
        """Every few seconds, name the match server and time it."""
        now = time.monotonic()
        if self._net_busy:
            return
        if self._server and now - self._last_net < 6.0:
            return
        self._net_busy = True
        self._last_net = now

        def run() -> None:
            try:
                from . import netscan

                info = netscan.describe(self._adb, self._serial)
                if not info:
                    return
                key = (info["ip"], info["port"])
                with self._lock:
                    self._server = info
                if key != self._server_key:
                    self._server_key = key
                    ping = info["ping"]
                    self.log(
                        f"game server {info['ip']}:{info['port']} "
                        f"ping {ping if ping is not None else '?'} ms"
                    )
            except Exception:  # noqa: BLE001
                pass
            finally:
                self._net_busy = False

        threading.Thread(target=run, daemon=True).start()

    def _update_esp(self, state) -> None:
        """Re-render the detection overlay at ~10 fps for the Vision tab."""
        reader = self._reader
        shot = getattr(reader, "last_shot", None) if reader is not None else None
        if shot is None:
            return
        now = time.monotonic()
        if now - self._esp_at < 0.2:
            return
        # Nobody is watching the Live view: skip annotation and JPEG encode
        # so the bot's own loop keeps its full time budget.
        if now - self._frame_at > 2.0:
            return
        self._esp_at = now
        try:
            import cv2

            from . import esp

            image = esp.annotate(shot, state)
            ok, buf = cv2.imencode(
                ".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
            )
            if ok:
                with self._lock:
                    self._esp_jpeg = buf.tobytes()
        except Exception:  # noqa: BLE001 - an overlay must never stop the bot
            pass

    def _publish(self, state) -> None:
        summary = state.summary()
        cycle = self._cycle.update(
            list(state.opponent_plays or []),
            list(state.opponent_cards or []),
            float(state.enemy_elixir or 0.0),
            float(state.t),
            bool(state.in_battle),
        )
        with self._lock:
            self._state = {"status": "running", **summary, "cycle": cycle}

    # ---- opponent card pictures -----------------------------------------

    def _plays_dir(self):
        from .paths import writable_dir

        folder = writable_dir() / "plays"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def _clear_play_shots(self) -> None:
        folder = self._plays_dir()
        for old in folder.glob("*.jpg"):
            try:
                old.unlink()
            except OSError:
                pass
        self._play_shot = 0

    def _capture_play(self, play: dict) -> bool:
        """Save a small picture of where the card was played.

        The arena is the only picture the bot has of their card, so the crop
        is the unit right after it landed: enough to recognise what it was
        without storing whole frames. Returns True when the picture is on
        disk."""
        if play.get("img"):
            return True
        reader = self._reader
        shot = getattr(reader, "last_shot", None) if reader is not None else None
        if shot is None:
            return False
        x = float(play.get("x") or 0.0)
        y = float(play.get("y") or 0.0)
        if x <= 0.0 or y <= 0.0:
            return False
        try:
            import cv2

            cx, cy = tile_to_screenshot(x, y)
            height, width = shot.shape[:2]
            x0 = max(0, min(width - 2, cx - 52))
            x1 = max(x0 + 1, min(width, cx + 52))
            y0 = max(0, min(height - 2, cy - 88))
            y1 = max(y0 + 1, min(height, cy + 12))
            crop = shot[y0:y1, x0:x1]
            if crop.size == 0:
                return False
            card = "".join(
                ch for ch in str(play.get("card") or "card") if ch.isalnum() or ch == "_"
            ) or "card"
            self._play_shot += 1
            name = f"{self._play_shot:03d}_{card}.jpg"
            ok, buf = cv2.imencode(
                ".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 85]
            )
            if not ok:
                return False
            (self._plays_dir() / name).write_bytes(buf.tobytes())
            play["img"] = name
            return True
        except Exception:  # noqa: BLE001 - a thumbnail must never stop the bot
            return False

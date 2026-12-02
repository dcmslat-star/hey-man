# CR BOT — project memory

Windows desktop Clash Royale bot (pixel vision, no game memory) that plays on a
MuMu emulator. This file is the durable context for anyone (human or agent)
working on it. Read `docs/STATE.md` for the current build/status before
starting, and update it when you finish a piece of work.

Repo: `C:\Users\darli\crbot` · venv: `.venv` · Shell: PowerShell

## Golden rules — do not break these

- Window title/taskbar: **CR BOT MADE BY SVJ**. Rail/footer brand: **CR BOT**.
  Discord handle: **svj_3612**. Themes: Mono, Snowflakes, intensity 1.
- **Keep every existing option, control, view and element id.** Redesigns change
  the look only; new panels get new ids. Never rename or remove an existing one.
- The bot plays from **pixel vision by default**. Pixel vision is the primary
  and always-available perception; a game update breaks layout, and the fix
  belongs in `screen_consts.py` / `towers.py`.
- **Memory reading is read-only `/proc/<pid>/mem` via adb root** and lives in
  `bot/memory.py` + `tools/`. It is the primary exact source for the opponent's
  live elixir, the cards they have revealed by playing them, and every unit's
  side, position and HP. The client is **not** sent the opponent's hidden
  eight-card deck, so `+0x2E0` is the revealed deck (cards as dropped), not the
  full list - do not claim otherwise. Pixel vision is the always-available
  fallback and the bot must still run when memory is unavailable. Offsets and
  heap-region bounds are version/build specific and live in
  `memory_offsets_v2.json`; re-derive them after a client update instead of
  trusting a stale sheet (build `17.456.261206`: king `libg+0x1CACE08`,
  character `libg+0x1CAC170`, hitpoints `libg+0x1CB31F8`). Every non-king
  character shares the same layout, so one offset set detects all of them. Card
  ids are the row positions in the client's own `spells_characters_base.csv`
  (26M+row), `spells_buildings_base.csv` (27M+row) and `spells_other_base.csv`
  (28M+row); `tools/extract_cards.py` rebuilds `data/card_ids.json` from the
  installed asset pack (148 ids, e.g. `26000106` = Ronin), and an id newer than
  the table is still detected as `card_<id>`. Verify a cached
  vtable offset is inside `libg.so` before use - a GID-fallback hit once cached
  a junk heap pointer as the king vtable. Use `tools/live_state.py`,
  `tools/unit_dump.py`, `tools/dump_scudo.py` and `tools/live_kings.py`.
  Still do **not** patch or modify game files, inject code, or ship signature
  scans / rooted agents.
- Never send Android BACK on the lobby (it raises "Exit Clash Royale?"). Close
  popups with their own buttons.
- Don't kill a running session mid-match to rebuild; wait for a between-match
  window (or build to a temp exe name and swap later).
- No secrets in this repo (licence signing keys, DPAPI blobs, tokens).

## Build, run, verify

```powershell
cd C:\Users\darli\crbot
.\.venv\Scripts\python.exe -m compileall -q bot tools main.py   # syntax gate
.\.venv\Scripts\python.exe tools\selftest.py                    # smoke
.\.venv\Scripts\python.exe tools\test_models.py                 # 9/9 engine registry
.\.venv\Scripts\python.exe tools\test_policy.py                 # 25/25
.\.venv\Scripts\python.exe tools\test_towers.py                 # 2/2
.\.venv\Scripts\python.exe tools\test_detection.py              # deck + screens
.\.venv\Scripts\python.exe tools\test_cycle.py                  # 7/7
.\.venv\Scripts\python.exe tools\test_hero.py                   # 3/3
.\.venv\Scripts\python.exe tools\test_report.py                 # 3/3
.\.venv\Scripts\python.exe tools\test_overlay.py                # 6/6
.\.venv\Scripts\python.exe tools\test_accounts.py               # keyless + redeem
.\.venv\Scripts\python.exe tools\test_discord.py                # key DM + bio
.\build.ps1                                                     # -> dist\ClashRoyaleBot.exe
```

`build.ps1` runs selftest, then PyInstaller `--onefile --windowed`, bundling
`models/ data/ ui/ config.json version.json`. Two `ClashRoyaleBot` processes at
launch are normal (PyInstaller parent + child). A rebuild needs the exe stopped:
`Get-Process ClashRoyaleBot -EA SilentlyContinue | Stop-Process -Force`.

Launch and drive it over its local API:

```powershell
Start-Process C:\Users\darli\crbot\dist\ClashRoyaleBot.exe
Invoke-RestMethod http://127.0.0.1:8765/api/update                      # version
Invoke-RestMethod http://127.0.0.1:8765/api/snapshot                    # state/logs
# POST /api/command  {"cmd":"start"|"stop"|"set"|"save"|"set-mode"|"deck-reset", "payload":{...}}
```

Runtime config is read from `writable_dir()/config.json` (appdata) when it
exists, else the bundled one. Logs: `writable_dir()/crbot.log`. Opponent card
pictures: `writable_dir()/plays/`.

Emulator: MuMu at `C:\Program Files\Netease\MuMuPlayer\nx_main\adb.exe`. If
`adb devices` is empty after a reboot: `& $adb connect 127.0.0.1:16384`. Device
is 720×1280; the canonical frame the vision code uses is **368×652**, ~2.5 fps,
screencap ≈300 ms. Taps go through `screenshot_to_device`.

## Architecture map

| File | Role |
| --- | --- |
| `main.py` | entry: config, auth, HTTP server, webview window |
| `bot/server.py` | local API + static UI (`/api/snapshot`, `/api/frame`, `/api/play/<file>`) |
| `bot/runner.py` | background loop: reader → policy → input, ESP, auto-queue, logging, snapshot |
| `bot/overlay.py` | Win32 layered "WELCOME TO SVJ" glow animation over the emulator |
| `bot/reader.py` | per-frame state: hand, elixir, in-battle, units, towers, opponent deck |
| `bot/gamestate.py` | `GameState` / `HandCard` dataclasses + `summary()` sent to UI |
| `bot/units_catalog.py`, `bot/vision.py`, `bot/models.py` | tile model, unit ids, ONNX wrappers |
| `bot/policy.py` | scoring policy (defence, attack, spells, placement rules) |
| `bot/learned.py` | learned combat policies (RoyaleFish ONNX) + observation encoder |
| `bot/engines.py` | combat-model registry (`heuristic`/Balanced, `defensive`/Turtle, `pressure`, `learned-*`, soon `sim-search`); `GuardedPolicy` wraps non-heuristic brains in `safe_action` |
| `bot/memory.py` | opt-in read-only adb memory reader (offsets per game version); pixel vision stays the fallback |
| `bot/oppdeck.py` | opponent deck/elixir inference from plays |
| `bot/cycle.py` | the bot's own 8-card hand queue (imported by `reader.py`) |
| `bot/oppcycle.py` | opponent hand / next card / elixir history for the Cycle tab |
| `bot/towers.py` | tower HP digit reader with layout + offset search |
| `bot/screens.py` | lobby/end/searching/modes-sheet classifiers and tap points |
| `bot/screen_consts.py` | every measured box, layout and canonical transform |
| `bot/mode_icons.py` | base64 72×72 icons used to identify Game Modes rows |
| `bot/hero.py` | hero ability timing |
| `bot/accounts.py`, `bot/keyauth.py`, `bot/signed.py` | keyless signup/login, `/api/auth/redeem`, offline Ed25519 licence |
| `ui/index.html`, `ui/assets/app.css` | single-page UI (all views in one file) |

## Hard-won gotchas

- **Game Modes sheet**: identify rows by template-matching each mode's own
  72×72 row icon (`mode_icons.py`), never by header offsets. Detect the sheet
  by the white "Game Modes" title band plus ≥0.80 icon match. It opens scrolled
  to the top. Close it with the chevron at `MODES_CLOSE_POINT = (184, 95)`.
- **Mode taps** use `MODES_TAP_X = 70` so a tap can never land on the Battle
  button if the sheet closed a frame early.
- **Auto-queue** only arms after a real match ends; it takes OK on the results
  screen (`end_tap_point(shot, allow_rematch=False)`) so a rematch can't skip
  the armed mode. One rotation through the enabled tabs per match.
- **in_battle** entry needs 2 consecutive frames with the elixir bar; exit
  needs the bar gone for ≥2.0 s (`_miss_since`). While hidden it keeps
  reporting the old `in_battle` so the queue can't arm mid-match.
- **Tower HP** digits are position-sensitive. Three layouts exist
  (`TOWER_LAYOUTS`: new 1v1 pads, 2v2 zoomed, pre-update 1v1). A layout is
  scored by how many numbers it reads; `_shift_search` finds moved numbers and
  needs two agreeing searches. Kings are searched 4× less often. Clear on
  match end so the lobby shows 0.
- **Policy placement**: squishy cards (`ranged`, `cycle`) keep
  ≥2.4 tiles from `FAST_MELEE` (royal_ghost, bandit, prince, mini_pekka, hog,
  …), ≥2.0 from other `TANKS`/`WINCONS`, ≥1.5 from small bodies — but spirits
  must still be allowed to land on a swarm. Buildings pull in front of the
  tower, spells only on real clusters. `safe_action()` in `policy.py` is the
  final gate for the heuristic engines: no card may land under a standing
  friendly tower; a spell there is allowed only when ≥2 enemies are within 2
  tiles, and a spell with no enemy within 2.6 is never played. **Learned models
  are the explicit exception**: `strategy.reference_attack` defaults to true and
  makes `GuardedPolicy` return the model's own decode untouched (sampled gate,
  the upstream placement mask, no safe_action), because that is how the
  RoyaleFish runner plays and the extra filter was rejecting real attacks.
  Turning the toggle off restores safe_action around them. `_cycle_play` must
  never cycle a spell - that bug put Vines on our own king. `vines` is a
  defensive enemy spell (entangles/grounds), never an `OWN_TROOP_SPELL`.
- **Opponent cards** are recorded even when the elixir estimate can't pay for
  one (`charged: false`), and a repeat of the same card within eight plays is
  the same unit re-acquired, not a new play. `bot/cycle.py` is the *bot's own*
  hand queue; the opponent tracker is `bot/oppcycle.py`. Overwriting the wrong
  one breaks every tick with a `TypeError`.
- **Auto-report** takes OK on the results screen (`end_tap_point(..., allow_rematch=False)`),
  never Play Again, which would start a new match before the report. It only
  reports a battle log entry labelled DEFEAT, walks battle log → opponent
  profile → cogwheel → Report → reason → submit, and times out after 45 s so
  the queue can never be blocked by a missed tap.
- **Welcome overlay** (`bot/overlay.py`) is a click-through Win32 layered
  window on the desktop, drawn as a screen-centred splash (not tied to the
  MuMu window, which put the title off to one side). It is not injected into
  the game and does not appear in ADB screenshots. It is created per call, so
  its class must be registered only once. A frame loop must compare elapsed
  seconds with `next_frame` (0-based); mixing an absolute `perf_counter()`
  with an elapsed `t` makes the loop never draw. `winsound` refuses
  `SND_ASYNC | SND_MEMORY` ("Cannot play asynchronously from memory") - play
  the chime with `SND_MEMORY` on its own thread so it is actually heard.
- **UI ids** feed the settings/commands. `set-mode` payloads are
  `1v1`, `2v2`, `ranked`, `trophy`. The mode tabs are the selector; there is
  one "Queue now" button instead of a duplicate dropdown. The duplicate
  "Queue mode" section is gone - do not re-add it.
- **Combat models** live in `bot/engines.py`; the selected one is
  `settings.strategy.model`, sent to the UI as `snapshot.engines` and switched
  live by `set strategy.model` (no restart). Variants wrap `ScoringPolicy` and
  pin strategy knobs on a deep copy, so saved settings are never mutated.
  Severity: `bot/policy.py` is still the one engine - do not delete it when
  adding a new brain. Entries with `status="soon"` must be non-selectable and
  `engines.create()` falls back to Balanced.
- **Accounts and the licence lock**: sign-up takes only a username and
  password (`AccountStore.register` creates a keyless record). The key is
  redeemed later in Products (`POST /api/auth/redeem`), which verifies it and
  binds it to the account + HWID. `_signed_in()` opens the app shell;
  `_licensed()` gates `/api/command`, `/api/frame` and `/api/play`. The UI
  greys out and blocks every `.nav-btn` except `products` while
  `licenceActive` is false. Never make Products require a licence - it is
  where the licence is entered. Discord-minted `CRBOT-` keys verify offline
  (`bot/signed.py`); redeem and re-login skip KeyAuth vars for them so they
  work with no network. `tools/test_accounts.py` redeems a freshly minted key
  end to end when `tools/key_private.pem` exists.
- **Discord key bot** (`tools/discord_admin.py`): the app description is set
  from `BIO` on startup (`PATCH /applications/@me`). There is no free key
  system: customers buy a key, and `/keydm user days:` (owner-only) DMs it
  spoilered and automatically gives that member the buyers role. `/download`
  is buyers-only and never mints a key; it sends `DISCORD_DOWNLOAD_URL` or
  attaches `DISCORD_LOADER_FILE`. All other admin commands are owner-only.
  The bot needs **Manage Roles** with its role above the buyers role.
- The UI polls `/api/snapshot` every 400 ms; the ESP JPEG only encodes while
  the Vision tab is being watched.

## Current status

See `docs/STATE.md`. Shipped line as of writing: **1.7.13** (live memory is
the exact source for opponent elixir, revealed cards, every unit's side/position/
HP, and tower HP, read through the game's own object manager
`libg+0x1DE1C78 -> +0x28 -> +0x90 -> +0x40`; the local king is chosen by arena
position and an ambiguous frame cannot copy our own cards into the opponent's
list; learned models run the upstream reference decode with no safe_action
rewrite by default - `strategy.reference_attack`; Models dropdown with four
usable RoyaleFish policies; keyless signup, licence redemption in Products,
every other channel locked until licensed, Discord key DMs, centred welcome
animation with sound, reliable auto-report, live-switchable Combat Model card
in Control).

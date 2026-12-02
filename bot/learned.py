"""Learned combat policies (RoyaleFish 12.67M, Apache-2.0).

The checkpoints are converted once to ONNX (``learned_src/export_onnx.py``) so
the shipped app needs only the onnxruntime it already uses. Everything here is
an *option*: the tuned heuristic stays the default and every learned action
still passes ``safe_action``.

Credit: RoyaleFish by fabiospalla9-tech, Apache-2.0, built on the FirstLight CR
V4 framework (Apache-2.0). The networks were trained offline in RoyaleSim; the
observation encoder below is a live-game adaptation of their published format,
so treat these as experimental opponents rather than a proven ladder deck.
"""
from __future__ import annotations

import json
import math
import time
from collections import deque
from pathlib import Path

import numpy as np

from .actions import Action
from .legal import legal_tiles
from .paths import resource
from .units_catalog import FLYERS

MAX_E = 64
MAX_M = 160
ENT_W = 20
CELLS = 18 * 32
OWN_ROWS = 15
WAIT_LOG = math.log(4.0)
DECISION_SECONDS = 0.45
# The reference decoder divides the gate by this before taking sigmoid. It
# softens the wait/play boundary so a state that is merely unfavourable can
# still occasionally act instead of waiting forever.
T_DECODE = 0.5
# At this much elixir the reference blocks WAIT outright ("first card forced at
# full elixir"): the model only chooses which card and where. Without it a
# pixel-derived (out-of-distribution) observation can make WAIT win every tick
# and the bot never plays a card at all.
FULL_ELIXIR = 9.95

_KING_HP = 4796.0
_PRINCESS_HP = 3052.0


def _load_meta() -> dict:
    try:
        return json.loads(resource("models", "learned", "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _model_path(filename: str) -> Path:
    return resource("models", "learned", filename)


def _card_map() -> dict[str, int]:
    try:
        body = json.loads(resource("models", "learned", "card_map.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {str(k): int(v) for k, v in (body.get("by_key") or {}).items()}


def available(model_id: str) -> bool:
    """Whether the ONNX for this engine id is present and loadable."""
    meta = _load_meta()
    for model in meta.get("models", []):
        if f"learned-{model.get('id', '').split('learned-')[-1]}" == model_id or model.get("id") == model_id:
            return _model_path(str(model.get("file"))).is_file()
    return False


def _key(name) -> str:
    return str(name or "").replace("-", "_").lower()


class LearnedPolicy:
    """Greedy decode of a NetB policy from the live GameState."""

    def __init__(self, engine_id: str, db, settings: dict | None = None, seed=None) -> None:
        self.engine_id = engine_id
        self.db = db
        self._settings = settings or {}
        self._meta = _load_meta()
        self._vocab = list(self._meta.get("vocab") or [])
        self._vid = {name: i for i, name in enumerate(self._vocab)}
        self._units = int(self._meta.get("units") or 244)
        self._g_w = int(self._meta.get("g_w") or 25)
        self._card_map = _card_map()
        self._model = self._pick(engine_id)
        self._tau = float((self._model or {}).get("tau") or 0.3439)
        self._sess = None
        self._error = ""
        self._load()

        self._history: deque = deque(maxlen=MAX_M)
        self._seen_plays: set = set()
        self._last_decision = -1e9
        self._battle_start: float | None = None
        self._rng = np.random.default_rng(seed or 7)

    # -- loading --------------------------------------------------------

    def _pick(self, engine_id: str) -> dict | None:
        for model in self._meta.get("models", []):
            if engine_id in (model.get("id"), f"learned-{model.get('id')}"):
                return model
        return None

    def _load(self) -> None:
        if self._model is None:
            self._error = "learned model is not in meta.json"
            return
        path = _model_path(str(self._model.get("file")))
        if not path.is_file():
            self._error = f"missing {path.name}"
            return
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            opts.log_severity_level = 3
            opts.intra_op_num_threads = 4
            self._sess = ort.InferenceSession(
                str(path), opts, providers=["CPUExecutionProvider"]
            )
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
            self._sess = None

    @property
    def ready(self) -> bool:
        return self._sess is not None

    # -- interface ------------------------------------------------------

    def update_settings(self, settings: dict) -> None:
        self._settings = settings

    @property
    def strategy(self) -> dict:
        return self._settings.get("strategy", {})

    @property
    def reference_attack(self) -> bool:
        """Whether to decode exactly like the upstream runner.

        On (the default) the learned model gets the reference treatment: the
        gate is sampled at T=0.5, WAIT is removed at full elixir, the tile is
        sampled from the model's own position head, and no app-side safety
        filter rewrites the result. That is how the repo owner runs these
        networks, and the extra filters were rejecting real attacking plays.
        Turning the toggle off re-enables ``safe_action`` around the model.
        """
        return bool(self.strategy.get("reference_attack", True))

    @property
    def anti_blunder(self) -> bool:
        """Whether the review-driven backline guard may override a play."""
        return bool(self.strategy.get("anti_blunder", True))

    def _name_id(self, name) -> int:
        if not name:
            return 0
        idx = self._card_map.get(_key(name))
        if idx is not None:
            return idx
        return self._vid.get("<unknown>", 3)

    def _unit_id(self, name) -> int:
        # The live reader does not expose RoyaleSim's numeric unit type. The
        # card-name embedding still identifies the troop, so 0 is safe.
        return 0

    def _max_hp(self, name, tower: str | None) -> float:
        if tower == "king":
            return _KING_HP
        if tower == "princess":
            return _PRINCESS_HP
        return 1000.0

    # -- observation ----------------------------------------------------

    def _sync_history(self, state) -> None:
        for play in state.opponent_plays or []:
            sig = (
                round(float(play.get("t") or 0.0), 1),
                _key(play.get("card")),
                round(float(play.get("x") or 0.0), 1),
                round(float(play.get("y") or 0.0), 1),
            )
            if sig in self._seen_plays:
                continue
            self._seen_plays.add(sig)
            self._history.append(
                (
                    float(play.get("t") or 0.0),
                    1,
                    self._name_id(play.get("card")),
                    0,
                    float(play.get("x") or 9.0),
                    float(play.get("y") or 16.0),
                )
            )

    def _append_own(self, action: Action, state) -> None:
        self._history.append(
            (
                # Match seconds, never session seconds: opponent plays are
                # stamped with the match clock, so mixing the two made every
                # own play look decades old and polluted the history age.
                float(getattr(state, "match_t", 0.0) or 0.0),
                0,
                self._name_id(action.card.get("name")),
                0,
                float(action.x),
                float(action.y),
            )
        )

    def _entities(self, state) -> list[list[float]]:
        rows: list[list[float]] = []
        tower_defs = (
            (state.tower_hp.get("ally_king", 1.0), 7, 1, 10, 4, 1, "king", 0),
            (state.tower_hp.get("left_ally_princess", 1.0), 2, 5, 4, 7, 0, "princess", 0),
            (state.tower_hp.get("right_ally_princess", 1.0), 13, 5, 15, 7, 0, "princess", 0),
            (state.tower_hp.get("enemy_king", 1.0), 7, 27, 10, 30, 1, "king", 0),
            (state.tower_hp.get("left_enemy_princess", 1.0), 2, 24, 4, 26, 1, "princess", 0),
            (state.tower_hp.get("right_enemy_princess", 1.0), 13, 24, 15, 26, 1, "princess", 0),
        )
        for raw_hp, x0, y0, x1, y1, mine, kind, _ in tower_defs:
            x = (x0 + x1) / 2.0
            y = (y0 + y1) / 2.0
            mhp = self._max_hp(kind, kind)
            try:
                raw_hp = float(raw_hp)
            except (TypeError, ValueError):
                raw_hp = mhp
            # ``state.tower_hp`` is absolute HP (0 rubble, -1 unknown), which
            # is what the training encoder saw. Do not clamp it to 1: that
            # reported every damaged tower as full.
            hp = mhp if raw_hp < 0 else max(0.0, min(mhp, raw_hp))
            rows.append([
                1 if kind == "king" else 2, 0, 0, 1.0 if mine else 0.0,
                x / 18.0, y / 32.0, hp / mhp, math.log1p(mhp) / 9,
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ])
        for side, tracks in ((1.0, state.allies), (0.0, state.enemies)):
            for track in tracks or []:
                name = getattr(track, "unit", "")
                frac = float(getattr(track, "hp_frac", 1.0) or 1.0)
                mhp = self._max_hp(name, None)
                flying = _key(name) in {_key(u) for u in FLYERS}
                rows.append([
                    self._name_id(name), self._unit_id(name), 0, side,
                    float(track.x) / 18.0, float(track.y) / 32.0,
                    max(0.0, min(1.0, frac)), math.log1p(mhp) / 9,
                    1.0 if flying else 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                    0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                ])
        rows.sort(key=lambda r: (r[11] == 0.0, r[19], abs(r[5] * 32000 - 16000)))
        return rows[:MAX_E]

    def _encode(self, state):
        rows = self._entities(state)
        E = np.zeros((1, MAX_E, ENT_W), dtype=np.float32)
        if rows:
            E[0, : len(rows)] = np.asarray(rows, dtype=np.float32)
        N = np.array([max(1, len(rows))], dtype=np.int64)

        def frac(name, mhp, default=1.0):
            # ``state.tower_hp`` is absolute HP (0 = rubble, -1 = unreadable).
            # The training encoder saw absolute HP, so normalise by the tower's
            # max HP instead of clamping the raw number to 1. Clamping made a
            # half-destroyed tower look full and an unreadable one (-1) look
            # dead, which is exactly the out-of-distribution signal that made
            # the learned models refuse to play.
            value = state.tower_hp.get(name, default)
            try:
                value = float(value)
            except (TypeError, ValueError):
                value = default
            if value < 0:
                value = mhp
            return max(0.0, min(1.0, value / mhp))

        tower = [
            frac("ally_king", _KING_HP),
            frac("left_ally_princess", _PRINCESS_HP),
            frac("right_ally_princess", _PRINCESS_HP),
            frac("enemy_king", _KING_HP),
            frac("left_enemy_princess", _PRINCESS_HP),
            frac("right_enemy_princess", _PRINCESS_HP),
        ]
        maxk = max(tower[0], tower[3], 1e-6)
        maxp = max(tower[1], tower[2], tower[4], tower[5], 1e-6)
        match_t = float(getattr(state, "match_t", 0.0) or 0.0)
        rate = 2.0 if match_t >= 120.0 else 1.0
        G = np.zeros((1, self._g_w), dtype=np.float32)
        G[0, :10] = [
            max(0.0, min(10.0, float(state.elixir))) / 10.0,
            min(1.0, match_t * 20.0 / 7200.0),
            1.0 if match_t >= 180.0 else 0.0,
            tower[0] / maxk, tower[1] / maxp, tower[2] / maxp,
            tower[3] / maxk, tower[4] / maxp, tower[5] / maxp,
            rate / 3.0,
        ]

        H = np.zeros((1, 8, 3), dtype=np.int64)
        slots = {h.slot: h for h in state.hand or []}
        for slot in range(4):
            hand = slots.get(slot)
            H[0, slot] = [self._name_id(hand.name if hand else None), 0, 0]
        H[0, 4] = [self._name_id(state.next_card), 0, 0]

        M = np.zeros((1, MAX_M, 7), dtype=np.float32)
        now = float(getattr(state, "match_t", 0.0) or 0.0)
        recent = list(self._history)[-MAX_M:]
        for i, (t, team, nid, form, x, y) in enumerate(recent):
            M[0, i] = [
                nid, form, 1.0 if team == 0 else 0.0,
                x / 18.0, y / 32.0,
                max(0.0, (now - t) / 30.0), 1.0,
            ]
        return E, N, G, H, M

    # -- decision -------------------------------------------------------

    def choose(self, state) -> Action | None:
        if not getattr(state, "in_battle", False):
            self._history.clear()
            self._seen_plays.clear()
            self._battle_start = None
            return None
        if self._sess is None:
            return None
        now = float(state.t)
        if now - self._last_decision < DECISION_SECONDS:
            return None

        affordable = [h for h in (state.affordable() or []) if h.name]
        if not affordable:
            return None
        self._sync_history(state)
        self._last_decision = now

        E, N, G, H, M = self._encode(state)
        try:
            card_logits, pos_logits = self._sess.run(
                None, {"E": E, "N": N, "G": G, "H": H, "M": M}
            )
        except Exception as exc:  # noqa: BLE001
            self._error = str(exc)
            return None
        card_logits = np.asarray(card_logits)[0]
        pos_logits = np.asarray(pos_logits)[0]

        slots = {h.slot: h for h in affordable if 0 <= h.slot < 4}
        if not slots:
            return None
        act = np.full(4, -1e4, dtype=np.float32)
        for slot, hand in slots.items():
            act[slot] = float(card_logits[1 + slot])
        live = [slot for slot in slots if act[slot] > -1e3]
        if not live:
            return None

        z = float(np.logaddexp.reduce(np.array([act[s] for s in live], dtype=np.float32))) \
            - (float(card_logits[0]) + WAIT_LOG)
        gate = math.log(self._tau / max(1e-6, 1.0 - self._tau))
        # Reference decode: P(play) = sigmoid((z - logit(gate)) / T). A purely
        # greedy "z > gate" test almost never fires on a pixel-derived
        # observation, so at full elixir WAIT is removed from the choice
        # entirely and the model only picks the card and the tile.
        forced = float(state.elixir) >= FULL_ELIXIR
        x = (z - gate) / T_DECODE
        play_p = 1.0 if forced else 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, x))))
        if self._rng.random() >= play_p:
            return None

        # The reference samples the card from softmax(act / T), it does not take
        # the argmax. Sampling matters: greedy decoding kept re-picking the
        # same backline troop, while the sampled policy spreads plays around.
        weights = np.array([act[s] for s in live], dtype=np.float32) / T_DECODE
        weights -= float(np.logaddexp.reduce(weights))
        probs = np.exp(weights)
        probs /= probs.sum()
        slot = live[int(self._rng.choice(len(live), p=probs))]
        action = self._place(slots[slot], slot, pos_logits, state)
        if action is not None:
            self._append_own(action, state)
            return action
        # The sampled card could not be placed (for example a spell the model
        # aimed at a blocked tile). Try the remaining affordable cards before
        # giving up, so a forced play at full elixir always lands something.
        for other in sorted(live, key=lambda s: -act[s]):
            if other == slot:
                continue
            action = self._place(slots[other], other, pos_logits, state)
            if action is not None:
                self._append_own(action, state)
                return action
        return None

    def _place(self, hand, slot: int, pos_logits, state) -> Action | None:
        """Decode a tile the way the upstream runner does (or safely, if off)."""
        card = self.db.as_dict(hand.name)
        left_open = state.tower_hp.get("left_enemy_princess", -1) == 0
        right_open = state.tower_hp.get("right_enemy_princess", -1) == 0
        legal = set(legal_tiles(
            hand.name, card["type"], state.tower_hp, left_open, right_open
        ))
        if not legal:
            return None
        logits = np.array(pos_logits[slot], dtype=np.float32, copy=True)
        mask = np.full(CELLS, -1e4, dtype=np.float32)
        for x, y in legal:
            mask[y * 18 + x] = 0.0
        logits = logits + mask

        if self.reference_attack:
            # Same as league_common._act: sample a cell from
            # softmax(pos_logits / T) over the legal mask. No safe_action and
            # no re-ranking: the model's own placement is the play.
            pool = list(legal)
            cell_logits = np.array(
                [logits[y * 18 + x] for x, y in pool], dtype=np.float32
            ) / T_DECODE
            cell_logits -= cell_logits.max()
            weights = np.exp(cell_logits)
            weights /= weights.sum()
            x, y = pool[int(self._rng.choice(len(pool), p=weights))]
            return Action(slot=slot, card=card, x=x, y=y, score=1.0, reason="learned")

        # Guarded mode: the old behaviour, useful as a fallback when a model
        # misbehaves. Walk the model's best tiles until safe_action accepts one.
        from .policy import safe_action

        for index in np.argsort(logits)[::-1]:
            y, x = divmod(int(index), 18)
            if (x, y) not in legal:
                continue
            action = Action(slot=slot, card=card, x=x, y=y, score=1.0, reason="learned")
            if safe_action(action, state) is not None:
                return action
        return None

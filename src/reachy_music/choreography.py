"""Motion generation: layered choreography driven by the beat clock, plus a safety limiter.

レイヤ合成:
  ① 周期   : 首・アンテナ・体の「技」（moves.py）。曲が変わるたびにランダムに組み合わせを選び直す
  ② アクセント: 拍ごとに減衰インパルスでアンテナを跳ね上げ、うなずきを強める（ダウンビートは倍率を掛ける）
  ③ エネルギー: 音量で全体の振幅を変える（任意）
信頼度が低いときは振幅を下げ、小さな「呼吸」の動きに切り替える。
"""

from __future__ import annotations

import logging
import math
import random
from collections import deque
from dataclasses import dataclass, fields

from reachy_music.config import ChoreoCfg, SafetyCfg
from reachy_music.moves import ANTENNA_MOVES, BODY_MOVES, HEAD_MOVES, geometry
from reachy_music.types import MotionTarget, SyncState

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Style:
    """One combination of moves: which head, antenna and body move to dance."""

    head: str
    antenna: str
    body: str

    def __str__(self) -> str:
        return f"{self.head}/{self.antenna}/{self.body}"

    def describe(self) -> str:
        return f"首: {HEAD_MOVES[self.head].label}、アンテナ: {ANTENNA_MOVES[self.antenna].label}、体: {BODY_MOVES[self.body].label}"


def meter_family(beats_per_bar: int) -> int:
    """2 for duple meters (2/4, 4/4: often confused with each other), 3 for triple, 0 if unknown."""
    if beats_per_bar <= 0:
        return 0
    return 3 if beats_per_bar % 3 == 0 else 2


def default_style(cfg: ChoreoCfg) -> Style:
    style = Style(cfg.head_move, cfg.antenna_move, cfg.body_move)
    for name, table in ((style.head, HEAD_MOVES), (style.antenna, ANTENNA_MOVES), (style.body, BODY_MOVES)):
        if name not in table:
            raise ValueError(f"unknown move: {name} (choose from {', '.join(table)})")
    return style


def smoothstep(x: float) -> float:
    x = max(0.0, min(1.0, x))
    return x * x * (3.0 - 2.0 * x)


def accent_impulse(state: SyncState, cfg: ChoreoCfg) -> float:
    """Decaying impulse after each beat, doubled (by default) on downbeats."""
    gain = cfg.downbeat_gain if state.is_downbeat else 1.0
    return gain * math.exp(-state.since_beat_s / cfg.accent_decay_s)


def choreograph(state: SyncState, t: float, cfg: ChoreoCfg, style: Style | None = None) -> MotionTarget:
    """Pure function: beat clock state (+ wall time for the idle motion) and a style -> motion target."""
    style = style or default_style(cfg)
    g = geometry(state)

    # ① 周期レイヤ（技）
    head, antenna, body_move = HEAD_MOVES[style.head], ANTENNA_MOVES[style.antenna], BODY_MOVES[style.body]
    z, roll, pitch, yaw = head.fn(g, cfg)
    pitch *= cfg.pitch_sign
    ant_r, ant_l = antenna.fn(g, cfg)
    body = body_move.fn(g, cfg)

    # ② アクセントレイヤ
    imp = accent_impulse(state, cfg)
    pitch += cfg.pitch_sign * cfg.accent_pitch_deg * imp
    kr, kl = antenna.accent(g) if antenna.accent is not None else (1.0, -1.0)
    acc = math.radians(cfg.accent_antenna_deg) * imp
    ant_r += kr * acc
    ant_l += kl * acc

    # ③ エネルギーレイヤ（任意）
    scale = 1.0
    if cfg.use_energy:
        scale = cfg.energy_min_scale + (1.0 - cfg.energy_min_scale) * max(0.0, min(1.0, state.energy))

    # 信頼度で「踊り」と「待機の呼吸」を混ぜる
    amp = smoothstep(state.confidence) * scale
    breath = cfg.idle_breath_mm * math.sin(2.0 * math.pi * t / cfg.idle_period_s)
    idle = 1.0 - smoothstep(state.confidence)

    return MotionTarget(
        z_mm=amp * z + idle * breath,
        roll_deg=amp * roll,
        pitch_deg=amp * pitch,
        yaw_deg=amp * yaw,
        antenna_right_rad=amp * ant_r,
        antenna_left_rad=amp * ant_l,
        body_yaw_rad=amp * body,
    )


def mix(a: MotionTarget, b: MotionTarget, w: float) -> MotionTarget:
    """(1 - w)·a + w·b for every axis."""
    return MotionTarget(**{f.name: (1.0 - w) * getattr(a, f.name) + w * getattr(b, f.name) for f in fields(MotionTarget)})


class Choreographer:
    """Picks a new random style when the song changes and cross-fades into it on a downbeat.

    曲の変わり目は、直近 switch_hold_s のあいだテンポが落ち着いていて（ばらつき switch_settle 以内）、
    前に技を選んだときのテンポから switch_tempo_change 以上変わったとき、または拍子の系統
    （2・4拍子系 ↔ 3拍子系）が switch_meter_hold_s 続けて変わったときとする（曲の切れ目で拍子の推定が
    一瞬揺れることがあるので、拍子は長めに見る）。テンポが動いている途中では
    切り替えない（1回の曲の変わり目で2回切り替わらないように）。切り替えは次の小節の頭で、
    blend_beats 拍かけて混ぜる。
    """

    def __init__(self, cfg: ChoreoCfg) -> None:
        if cfg.style_mode not in ("random", "fixed"):
            raise ValueError(f"unknown choreo.style_mode: {cfg.style_mode}")
        self.cfg = cfg
        self.rng = random.Random(cfg.seed)
        self.style = default_style(cfg)
        self.changes = 0  # 技を選び直した回数（app がログを出すのに使う）
        self._prev: Style | None = None
        self._blend_start = 0.0
        self._ref_bpm: float | None = None
        self._ref_meter = 0  # 拍子の系統（0 = 不明、2 = 2・4拍子系、3 = 3拍子系）
        self._history: deque[tuple[float, float, int]] = deque()  # (t, bpm, 拍子の系統)
        self._armed = False
        self._last_beat = -1

    def _pick(self, bpm: float) -> Style:
        def choose(table: dict, current: str) -> str:
            names = [n for n, m in table.items() if bpm <= m.max_bpm and n != current]
            return self.rng.choice(names or [current])

        s = self.style
        return Style(choose(HEAD_MOVES, s.head), choose(ANTENNA_MOVES, s.antenna), choose(BODY_MOVES, s.body))

    def _switch(self, state: SyncState, t: float, first: bool) -> None:
        new = self._pick(state.bpm)
        if not first:
            self._prev, self._blend_start = self.style, t
        self.style = new
        self._ref_bpm, self._ref_meter = state.bpm, meter_family(state.beats_per_bar)
        self._armed = False
        self.changes += 1

    def _update(self, state: SyncState, t: float) -> None:
        cfg = self.cfg
        new_beat = state.beat_index != self._last_beat
        self._last_beat = state.beat_index
        if cfg.style_mode != "random":
            return
        if state.confidence < cfg.switch_min_conf:
            self._history.clear()  # 曲間や不安定なときの値で判定しない
            return
        if self._ref_bpm is None:  # 最初にロックしたとき（まだ振幅が小さいので、そのまま切り替える）
            self._switch(state, t, first=True)
            return

        family = meter_family(state.beats_per_bar)
        if self._ref_meter == 0 and family:
            self._ref_meter = family  # 拍子が後からわかったときは、変化とみなさない
        self._history.append((t, state.bpm, family))
        keep = max(cfg.switch_hold_s, cfg.switch_meter_hold_s)
        while self._history and t - self._history[0][0] > keep:
            self._history.popleft()
        span = t - self._history[0][0]
        if not self._armed:
            recent = [b for ti, b, _ in self._history if t - ti <= cfg.switch_hold_s]
            settled = span >= 0.9 * cfg.switch_hold_s and max(recent) / min(recent) - 1.0 <= cfg.switch_settle
            tempo_changed = settled and abs(math.log(state.bpm / self._ref_bpm)) > math.log1p(cfg.switch_tempo_change)
            families = {f for _, _, f in self._history}
            meter_changed = (span >= 0.9 * cfg.switch_meter_hold_s and len(families) == 1 and family
                             and self._ref_meter and family != self._ref_meter)
            self._armed = bool(tempo_changed or meter_changed)
        if self._armed and new_beat and (state.bar_pos == 1 or state.beats_per_bar == 0):
            self._switch(state, t, first=False)

    def step(self, state: SyncState, t: float) -> MotionTarget:
        self._update(state, t)
        target = choreograph(state, t, self.cfg, self.style)
        if self._prev is not None:
            dur = max(1e-3, self.cfg.blend_beats * state.period_s)
            w = smoothstep((t - self._blend_start) / dur)
            if w >= 1.0:
                self._prev = None
            else:
                target = mix(choreograph(state, t, self.cfg, self._prev), target, w)
        return target


class SafetyLimiter:
    """Clamp every axis to its limit and rate-limit changes between ticks."""

    _ROT = ("roll_deg", "pitch_deg", "yaw_deg")
    _TRANS = ("x_mm", "y_mm", "z_mm")
    _ANT = ("antenna_right_rad", "antenna_left_rad")

    def __init__(self, cfg: SafetyCfg) -> None:
        self.cfg = cfg
        self._prev: MotionTarget | None = None
        self._limits = {
            "x_mm": cfg.max_x_mm,
            "y_mm": cfg.max_y_mm,
            "z_mm": cfg.max_z_mm,
            "roll_deg": cfg.max_roll_deg,
            "pitch_deg": cfg.max_pitch_deg,
            "yaw_deg": cfg.max_yaw_deg,
            "antenna_right_rad": math.radians(cfg.max_antenna_deg),
            "antenna_left_rad": math.radians(cfg.max_antenna_deg),
            "body_yaw_rad": math.radians(cfg.max_body_yaw_deg),
        }

    def reset(self, current: MotionTarget | None = None) -> None:
        self._prev = current

    def _max_delta(self, name: str, dt: float) -> float:
        if name in self._TRANS:
            return self.cfg.max_rate_mm_s * dt
        if name in self._ANT:
            return math.radians(self.cfg.max_antenna_rate_deg_s) * dt
        if name == "body_yaw_rad":
            return math.radians(self.cfg.max_rate_deg_s) * dt
        return self.cfg.max_rate_deg_s * dt

    def apply(self, target: MotionTarget, dt: float) -> MotionTarget:
        values = {}
        for f in fields(MotionTarget):
            v = getattr(target, f.name)
            lim = self._limits[f.name]
            v = max(-lim, min(lim, v))
            if self._prev is not None and dt > 0:
                prev = getattr(self._prev, f.name)
                d = self._max_delta(f.name, dt)
                v = max(prev - d, min(prev + d, v))
            values[f.name] = v
        out = MotionTarget(**values)
        self._prev = out
        return out

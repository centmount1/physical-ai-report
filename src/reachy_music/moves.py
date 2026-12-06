"""Dance moves: pure functions from the beat clock to joint offsets.

振付の「技」の一覧。首（頭）・アンテナ・体の3部位に分け、それぞれ数種類の動きを用意する。
曲が変わるたびに、各部位から1つずつランダムに選んで組み合わせる（choreography.Choreographer）。
各関数は拍の位相だけで決まる純粋関数で、振幅は ChoreoCfg の値を基準にした倍率で書く。

記号: φ = 拍の中の位相（0 = 拍の瞬間）、ψ = 小節の中の位相、
      s2 = 2拍で1往復（偶数拍で +1、奇数拍で -1）、b = 拍ごとの上下（拍の瞬間に +1）
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from reachy_music.config import ChoreoCfg
from reachy_music.types import SyncState

TWO_PI = 2.0 * math.pi


@dataclass(frozen=True)
class BeatGeometry:
    phase: float  # φ: 0..1 within the beat (0 = on the beat)
    beat_index: int
    beats_per_bar: int
    beat_in_bar: int  # 0-based
    bar_index: int

    @property
    def bar_phase(self) -> float:  # ψ: 0..1 within the bar
        return (self.beat_in_bar + self.phase) / self.beats_per_bar

    @property
    def s2(self) -> float:  # 2拍で1往復。拍の瞬間に左右の端（偶数拍で +1）
        return math.cos(math.pi * ((self.beat_index % 2) + self.phase))

    @property
    def bob(self) -> float:  # 拍の瞬間に +1
        return math.cos(TWO_PI * self.phase)

    @property
    def even_beat(self) -> bool:
        return self.beat_index % 2 == 0


def geometry(state: SyncState) -> BeatGeometry:
    bpb = state.beats_per_bar if state.beats_per_bar > 0 else 4
    beat_in_bar = (state.bar_pos - 1) if state.bar_pos > 0 else state.beat_index % bpb
    return BeatGeometry(state.phase, state.beat_index, bpb, beat_in_bar, (state.beat_index - beat_in_bar) // bpb)


# (z [mm], roll [deg], pitch [deg], yaw [deg])。pitch は + が下向き（pitch_sign は呼び出し側で掛ける）
HeadFn = Callable[[BeatGeometry, ChoreoCfg], tuple[float, float, float, float]]
# (right [rad], left [rad])。右 +・左 - で左右対称に外側へ開く
AntennaFn = Callable[[BeatGeometry, ChoreoCfg], tuple[float, float]]
BodyFn = Callable[[BeatGeometry, ChoreoCfg], float]


@dataclass(frozen=True)
class Move:
    label: str  # レポート・ログ用の説明
    fn: Callable
    max_bpm: float = math.inf  # これより速い曲では選ばない（細かすぎる動きを避ける）
    # アンテナのアクセント（拍で跳ね上げる量）を左右にどう配るか。None なら左右対称（右 +1・左 -1）
    accent: Callable[[BeatGeometry], tuple[float, float]] | None = None


# ----------------------------------------------------------------------------- 首
def _head_sway(g: BeatGeometry, c: ChoreoCfg):
    return -0.5 * c.bob_z_mm * g.bob, -c.sway_roll_deg * g.s2, 0.5 * c.nod_pitch_deg * g.bob, c.sway_yaw_deg * g.s2


def _head_nod(g: BeatGeometry, c: ChoreoCfg):
    yaw = 0.35 * c.sway_yaw_deg * math.sin(TWO_PI * g.bar_phase)
    return -0.5 * c.bob_z_mm * g.bob, 0.0, c.nod_pitch_deg * (0.4 + 0.5 * g.bob), yaw


def _head_tilt(g: BeatGeometry, c: ChoreoCfg):
    return -0.5 * c.bob_z_mm * g.bob, 2.0 * c.sway_roll_deg * g.s2, 0.3 * c.nod_pitch_deg * g.bob, 0.25 * c.sway_yaw_deg * g.s2


def _head_circle(g: BeatGeometry, c: ChoreoCfg):
    a = TWO_PI * g.bar_phase
    return (-0.3 * c.bob_z_mm * g.bob, 1.6 * c.sway_roll_deg * math.cos(a), c.nod_pitch_deg * math.sin(a),
            0.4 * c.sway_yaw_deg * math.sin(a))


def _head_bounce(g: BeatGeometry, c: ChoreoCfg):
    b2 = math.cos(2.0 * TWO_PI * g.phase)  # 8分音符で上下
    return -0.5 * c.bob_z_mm * b2, 0.0, 0.4 * c.nod_pitch_deg * b2, 0.5 * c.sway_yaw_deg * g.s2


def _head_look(g: BeatGeometry, c: ChoreoCfg):
    return (-0.5 * c.bob_z_mm * g.bob, 0.0, 0.5 * c.nod_pitch_deg * g.bob,
            1.3 * c.sway_yaw_deg * math.cos(TWO_PI * g.bar_phase))


HEAD_MOVES: dict[str, Move] = {
    "sway": Move("2拍で左右に首を振る", _head_sway),
    "nod": Move("拍ごとに大きくうなずく", _head_nod),
    "tilt": Move("首を左右にかしげる", _head_tilt),
    "circle": Move("1小節で頭をぐるっと回す", _head_circle),
    "bounce": Move("8分音符で小刻みに上下", _head_bounce, max_bpm=115.0),
    "look": Move("1小節かけて左右を見渡す", _head_look),
}


# ----------------------------------------------------------------------------- アンテナ
def _ant_mirror(g: BeatGeometry, c: ChoreoCfg):
    a = math.radians(c.antenna_base_deg) * math.sin(TWO_PI * g.phase)
    return a, -a


def _ant_lean(g: BeatGeometry, c: ChoreoCfg):
    a = 1.5 * math.radians(c.antenna_base_deg) * g.s2
    return a, a  # 左右が同じ向きに傾く


def _ant_flap(g: BeatGeometry, c: ChoreoCfg):
    a = math.radians(c.antenna_base_deg) * math.sin(2.0 * TWO_PI * g.phase)
    return a, -a


def _ant_wave(g: BeatGeometry, c: ChoreoCfg):
    a = 1.8 * math.radians(c.antenna_base_deg)
    return a * math.sin(TWO_PI * g.bar_phase), -a * math.sin(TWO_PI * g.bar_phase - math.pi / 2)


def _ant_ping(g: BeatGeometry, c: ChoreoCfg):
    return 0.0, 0.0


def _ant_tick(g: BeatGeometry, c: ChoreoCfg):
    a = 0.3 * math.radians(c.antenna_base_deg) * math.sin(TWO_PI * g.phase)
    return a, -a


ANTENNA_MOVES: dict[str, Move] = {
    "mirror": Move("左右対称にパタパタ", _ant_mirror),
    "lean": Move("2本そろって左右に傾ける", _ant_lean,
                 accent=lambda g: (0.8, 0.8) if g.even_beat else (-0.8, -0.8)),
    "flap": Move("8分音符で細かく羽ばたく", _ant_flap, max_bpm=125.0),
    "wave": Move("左右をずらして波のように", _ant_wave, accent=lambda g: (0.6, -0.6)),
    "ping": Move("止めておき拍でピンと跳ねる", _ant_ping, accent=lambda g: (1.1, -1.1)),
    "tick": Move("拍ごとに右・左と交互に跳ねる", _ant_tick,
                 accent=lambda g: (1.1, 0.0) if g.even_beat else (0.0, -1.1)),
}


# ----------------------------------------------------------------------------- 体
def _body_bar(g: BeatGeometry, c: ChoreoCfg):
    return math.radians(c.body_yaw_deg) * math.sin(TWO_PI * g.bar_phase)


def _body_half(g: BeatGeometry, c: ChoreoCfg):
    return 1.3 * math.radians(c.body_yaw_deg) * math.sin(math.pi * ((g.bar_index % 2) + g.bar_phase))


def _body_twist(g: BeatGeometry, c: ChoreoCfg):
    return 0.5 * math.radians(c.body_yaw_deg) * g.s2


def _body_still(g: BeatGeometry, c: ChoreoCfg):
    return 0.0


BODY_MOVES: dict[str, Move] = {
    "bar": Move("1小節で体を左右に回す", _body_bar),
    "half": Move("2小節かけて大きく回す", _body_half),
    "twist": Move("2拍で小さくひねる", _body_twist),
    "still": Move("体は止めて首で踊る", _body_still),
}

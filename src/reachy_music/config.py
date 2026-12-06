"""Typed configuration loaded from YAML.

既定値はこのファイルの dataclass に持ち、`config/default.yaml` に同じ値を一覧として書く
（両者が一致することをテストで確認する）。`config/local.yaml`（git 管理外）や
コマンドライン引数で上書きできる。
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class AudioFileCfg:
    path: str = ""
    play: bool = True  # Mac のスピーカーで再生しながら解析する
    start_s: float = 0.0


@dataclass
class HostMicCfg:
    device: str | int | None = None


@dataclass
class AudioCfg:
    source: str = "file"  # file | host_mic | reachy
    sample_rate: int = 16000
    chunk_s: float = 0.05
    ring_seconds: float = 12.0
    input_latency_s: float = 0.0
    silence_rms: float = 1.0e-6
    fill_gaps: bool = False  # ロボットのマイク: 途中で失われた音声を、時刻を見て無音で埋める（受信バッファが小さいとき用）
    file: AudioFileCfg = field(default_factory=AudioFileCfg)
    host_mic: HostMicCfg = field(default_factory=HostMicCfg)


@dataclass
class MetronomeCfg:
    bpm: float = 120.0
    beats_per_bar: int = 4


@dataclass
class TrackerCfg:
    backend: str = "beat_this"  # beat_this（AI）| metronome（開発用）
    window_s: float = 10.0
    min_window_s: float = 4.0
    hop_s: float = 0.5
    edge_margin_s: float = 0.4
    min_bpm: float = 60.0
    max_bpm: float = 180.0
    min_beats: int = 4
    min_downbeats: int = 3
    tempo_fit: str = "quadratic"  # linear（窓の平均テンポ）| quadratic（窓の終わりの瞬間テンポ）
    quad_min_beats: int = 8  # quadratic を使う最少の拍数
    quad_max_change: float = 0.05  # 1拍あたりの周期の変化率がこれを超える当てはめは捨てる
    min_rms: float = 0.0003
    target_rms: float = 0.05  # 推論の前に音量をこの値にそろえる
    max_gain_db: float = 40.0  # そろえるときの増幅の上限
    device: str = "auto"  # auto | cpu | mps
    checkpoint: str = "final0"
    metronome: MetronomeCfg = field(default_factory=MetronomeCfg)


@dataclass
class SyncCfg:
    rate_hz: float = 50.0
    kp_phase: float = 0.3
    alpha_period: float = 0.3
    max_phase_step: float = 0.08
    lead_s: float = 0.15
    min_confidence: float = 0.3
    hold_s: float = 3.0
    fade_s: float = 1.5
    bar_switch_count: int = 2


@dataclass
class ChoreoCfg:
    sway_yaw_deg: float = 14.0
    sway_roll_deg: float = 5.0
    bob_z_mm: float = 6.0
    nod_pitch_deg: float = 6.0
    pitch_sign: float = 1.0
    body_yaw_deg: float = 15.0
    antenna_base_deg: float = 12.0
    accent_pitch_deg: float = 4.0
    accent_antenna_deg: float = 30.0
    accent_decay_s: float = 0.12
    downbeat_gain: float = 2.0
    idle_breath_mm: float = 1.5
    idle_period_s: float = 4.0
    use_energy: bool = False
    energy_min_scale: float = 0.5
    style_mode: str = "random"  # random（曲が変わるたびに技を選び直す）| fixed（下の3つで固定）
    head_move: str = "sway"  # 首の技（moves.HEAD_MOVES）。random では最初の曲を選ぶまでの値
    antenna_move: str = "mirror"  # アンテナの技（moves.ANTENNA_MOVES）
    body_move: str = "bar"  # 体の技（moves.BODY_MOVES）
    seed: int | None = None  # 乱数の種（null = 毎回ちがう組み合わせ）
    switch_tempo_change: float = 0.12  # テンポがこの割合以上変わったら「曲が変わった」とみなす
    switch_hold_s: float = 1.0  # テンポがこの時間落ち着いていたら判定する [s]
    switch_settle: float = 0.025  # 「落ち着いている」とみなすテンポのばらつき（最大/最小 - 1）
    switch_meter_hold_s: float = 3.0  # 拍子の系統がこの時間続けて変わっていたら切り替える [s]
    switch_min_conf: float = 0.5  # 切り替えの判定に使う最低の信頼度
    blend_beats: float = 1.0  # 前の技から新しい技へ混ぜる長さ [拍]


@dataclass
class SafetyCfg:
    max_x_mm: float = 10.0
    max_y_mm: float = 10.0
    max_z_mm: float = 12.0
    max_roll_deg: float = 12.0
    max_pitch_deg: float = 15.0
    max_yaw_deg: float = 30.0
    max_body_yaw_deg: float = 40.0
    max_antenna_deg: float = 70.0
    max_rate_deg_s: float = 300.0
    max_rate_mm_s: float = 150.0
    max_antenna_rate_deg_s: float = 900.0


@dataclass
class RobotCfg:
    mode: str = "dry"  # dry | sim | real
    host: str = "reachy-mini.local"
    wake_on_start: bool = True
    sleep_on_exit: bool = True
    disable_motors_on_exit: bool = True  # 就寝後にモーターを無効（脱力）に戻す
    max_consecutive_errors: int = 3
    transition_s: float = 1.0
    webrtc_latency_ms: int | None = 80  # ロボットのマイクの受信バッファ [ms]（null = SDK のまま、10 ms）


@dataclass
class LogCfg:
    enabled: bool = True
    dir: str = "logs"
    state_rate_hz: float = 10.0
    status_interval_s: float = 1.0


@dataclass
class Config:
    audio: AudioCfg = field(default_factory=AudioCfg)
    tracker: TrackerCfg = field(default_factory=TrackerCfg)
    sync: SyncCfg = field(default_factory=SyncCfg)
    choreo: ChoreoCfg = field(default_factory=ChoreoCfg)
    safety: SafetyCfg = field(default_factory=SafetyCfg)
    robot: RobotCfg = field(default_factory=RobotCfg)
    log: LogCfg = field(default_factory=LogCfg)


def _apply(obj: Any, data: dict[str, Any], where: str) -> None:
    """Recursively copy `data` into dataclass `obj`, rejecting unknown keys."""
    fields = {f.name: f for f in dataclasses.fields(obj)}
    for key, value in data.items():
        if key not in fields:
            raise KeyError(f"unknown config key: {where}{key}")
        current = getattr(obj, key)
        if dataclasses.is_dataclass(current):
            if not isinstance(value, dict):
                raise TypeError(f"config key {where}{key} must be a mapping")
            _apply(current, value, f"{where}{key}.")
        else:
            if isinstance(current, float) and isinstance(value, int) and not isinstance(value, bool):
                value = float(value)
            setattr(obj, key, value)


def set_dotted(cfg: Config, dotted: str, value: Any) -> None:
    """Set e.g. `sync.lead_s` to `value`."""
    *parents, leaf = dotted.split(".")
    data: dict[str, Any] = {leaf: value}
    for p in reversed(parents):
        data = {p: data}
    _apply(cfg, data, "")


def load_config(paths: list[Path] | None = None) -> Config:
    """Build a Config from defaults, then apply each existing YAML file in order."""
    cfg = Config()
    for path in paths or []:
        if not path.exists():
            continue
        with path.open(encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        _apply(cfg, data, "")
    return cfg

"""Turn backend beat/downbeat detections on an audio window into a beat-grid estimate.

窓内の拍時刻から、テンポ（周期）・位相基準（直近の信頼できる拍）・小節位置・信頼度を求める。
`estimate_grid` は純粋関数なので、モデルなしでテストできる。
"""

from __future__ import annotations

import logging
import math
import time

import numpy as np

from reachy_music.beat_backends.base import BeatBackend
from reachy_music.config import MetronomeCfg, TrackerCfg
from reachy_music.types import BeatEstimate

log = logging.getLogger(__name__)


def rms_to_energy(rms: float) -> float:
    """Map RMS to 0..1 on a log scale (-50 dBFS -> 0, -10 dBFS -> 1)."""
    db = 20.0 * math.log10(max(rms, 1e-12))
    return max(0.0, min(1.0, (db + 50.0) / 40.0))


def estimate_grid(
    beats_rel: np.ndarray,
    downbeats_rel: np.ndarray,
    window_len: float,
    t_end: float,
    cfg: TrackerCfg,
    *,
    rms: float = 1.0,
    now: float | None = None,
    infer_ms: float = 0.0,
) -> BeatEstimate | None:
    """Fit a beat grid to detections made on a window ending at monotonic time `t_end`."""
    beats = np.sort(np.asarray(beats_rel, dtype=np.float64))
    if rms < cfg.min_rms or len(beats) < cfg.min_beats:
        return None
    ibi = np.diff(beats)
    t0 = float(np.median(ibi))
    if t0 <= 0:
        return None

    # 位相基準に使うのは、窓の末尾から edge_margin_s より前の拍だけ（末尾付近は未来の文脈が無く不安定）
    usable = beats[beats <= window_len - cfg.edge_margin_s]
    if len(usable) < 2:
        return None
    ref = usable[-1]
    k = np.round((usable - ref) / t0)
    if len(usable) >= 3 and np.ptp(k) > 0:
        period_fit, t_ref_rel = np.polyfit(k, usable, 1)
        if cfg.tempo_fit == "quadratic" and len(usable) >= cfg.quad_min_beats:
            # t(k) = c2·k² + c1·k + c0（k = 0 が位相基準の拍）。c1 は基準の拍での周期 = 窓の終わりの瞬間テンポ
            c2, c1, c0 = np.polyfit(k, usable, 2)
            if c1 > 0 and abs(2.0 * c2 / c1) <= cfg.quad_max_change:
                period_fit, t_ref_rel = c1, c0
    else:
        period_fit, t_ref_rel = t0, ref
    period_fit = float(period_fit)
    if period_fit <= 0:
        return None

    # 信頼度: 拍間隔の揃い具合 × 期待される拍数に対する検出数
    rel_mad = float(np.median(np.abs(ibi - t0)) / t0)
    regularity = max(0.0, min(1.0, 1.0 - rel_mad / 0.08))
    expected = window_len / t0
    coverage = max(0.0, min(1.0, len(beats) / (0.8 * expected)))
    confidence = regularity * coverage

    # テンポを [min_bpm, max_bpm] に収める（倍・半分の取り違えの補正）
    period = period_fit
    while 60.0 / period > cfg.max_bpm:
        period *= 2.0
    while 60.0 / period < cfg.min_bpm:
        period /= 2.0
    octave_corrected = not math.isclose(period, period_fit)

    beats_per_bar = 0
    bar_pos_ref = 0
    downs = np.sort(np.asarray(downbeats_rel, dtype=np.float64))
    if not octave_corrected and len(downs) >= max(2, cfg.min_downbeats):
        counts = np.round(np.diff(downs) / period_fit)
        counts = counts[(counts >= 2) & (counts <= 7)]
        if len(counts):
            beats_per_bar = int(round(float(np.median(counts))))
    if beats_per_bar > 0:
        before = downs[downs <= t_ref_rel + 0.25 * period_fit]
        if len(before):
            n = int(round((t_ref_rel - before[-1]) / period_fit))
            bar_pos_ref = n % beats_per_bar + 1

    t_start = t_end - window_len
    return BeatEstimate(
        t_wall=now if now is not None else t_end,
        period_s=period,
        t_beat_ref=t_start + float(t_ref_rel),
        bar_pos_ref=bar_pos_ref,
        beats_per_bar=beats_per_bar,
        confidence=confidence,
        energy=rms_to_energy(rms),
        infer_ms=infer_ms,
    )


class BeatTracker:
    """Runs a backend on an audio window and converts the result to a BeatEstimate."""

    def __init__(self, backend: BeatBackend, cfg: TrackerCfg, sample_rate: int) -> None:
        self.backend = backend
        self.cfg = cfg
        self.sample_rate = sample_rate
        self._warned_silence = False

    def process(self, audio: np.ndarray, t_end: float, now: float, silence_rms: float = 0.0) -> BeatEstimate | None:
        window_len = len(audio) / self.sample_rate
        if window_len < self.cfg.min_window_s:
            return None
        rms = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        if rms < silence_rms:
            if not self._warned_silence:
                log.warning("input is exactly silent (rms=%.2e): microphone may be returning zeros", rms)
                self._warned_silence = True
            return None
        self._warned_silence = False
        if rms < self.cfg.min_rms:
            return None
        # 音量をそろえる（マイクの感度や距離による差を吸収する。雑音を増幅した場合は信頼度が下がる）
        gain = min(self.cfg.target_rms / rms, 10.0 ** (self.cfg.max_gain_db / 20.0))
        t0 = time.perf_counter()
        beats, downbeats = self.backend.infer((audio * gain).astype(np.float32), self.sample_rate)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return estimate_grid(beats, downbeats, window_len, t_end, self.cfg, rms=rms, now=now, infer_ms=infer_ms)


class Metronome:
    """Development stand-in for the tracker: a perfect fixed-tempo beat grid starting at `t0`."""

    def __init__(self, cfg: MetronomeCfg, t0: float) -> None:
        self.period = 60.0 / cfg.bpm
        self.beats_per_bar = cfg.beats_per_bar
        self.t0 = t0

    def estimate(self, now: float) -> BeatEstimate:
        k = math.floor((now - self.t0) / self.period)
        return BeatEstimate(
            t_wall=now,
            period_s=self.period,
            t_beat_ref=self.t0 + k * self.period,
            bar_pos_ref=k % self.beats_per_bar + 1,
            beats_per_bar=self.beats_per_bar,
            confidence=1.0,
        )

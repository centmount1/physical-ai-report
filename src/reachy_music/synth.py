"""Synthetic test music with known beat and downbeat times.

テストと開発用に、正解の拍・ダウンビート時刻が分かっている合成音源を作る。
ドラム（キック・スネア・ハイハット）に加え、小節ごとにコードを変えてダウンビートの手がかりにする。
著作権の心配がなく、実機の初期確認にも使える。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# 小節ごとのコード進行（C - Am - F - G）。各要素は (ルート, 3度, 5度) の周波数 [Hz]
_PROGRESSION = (
    (130.81, 164.81, 196.00),
    (110.00, 130.81, 164.81),
    (87.31, 110.00, 130.81),
    (98.00, 123.47, 146.83),
)


@dataclass(frozen=True)
class SynthTrack:
    signal: np.ndarray  # mono float32
    sample_rate: int
    beats_s: np.ndarray
    downbeats_s: np.ndarray
    bpm: float
    beats_per_bar: int


def _env(n: int, sr: int, decay_s: float) -> np.ndarray:
    t = np.arange(n) / sr
    return np.exp(-t / decay_s)


def _add(dst: np.ndarray, src: np.ndarray, start: int) -> None:
    if start >= len(dst):
        return
    end = min(len(dst), start + len(src))
    dst[start:end] += src[: end - start]


def make_track(
    bpm: float = 120.0,
    beats_per_bar: int = 4,
    seconds: float = 20.0,
    sample_rate: int = 22050,
    style: str = "drums",
    seed: int = 0,
) -> SynthTrack:
    """Render a synthetic track. `style` is "drums" (drum loop + chords) or "click" (accented metronome)."""
    if style not in ("drums", "click"):
        raise ValueError(f"unknown style: {style}")
    rng = np.random.default_rng(seed)
    n_total = int(seconds * sample_rate)
    out = np.zeros(n_total, dtype=np.float64)
    period = 60.0 / bpm
    n_beats = int(np.floor((seconds - 1e-9) / period)) + 1  # 窓の終わりまで拍を鳴らす
    beats = np.arange(n_beats) * period
    downbeats = beats[::beats_per_bar]

    sr = sample_rate
    t_kick = np.arange(int(0.25 * sr)) / sr
    kick = np.sin(2 * np.pi * (50 * t_kick + 70 * 0.04 * (1 - np.exp(-t_kick / 0.04)))) * _env(len(t_kick), sr, 0.12)
    snare = rng.standard_normal(int(0.2 * sr)) * _env(int(0.2 * sr), sr, 0.06) * 0.5
    snare += np.sin(2 * np.pi * 190 * np.arange(len(snare)) / sr) * _env(len(snare), sr, 0.05) * 0.4
    hat_noise = rng.standard_normal(int(0.05 * sr))
    hat = np.diff(hat_noise, prepend=0.0) * _env(len(hat_noise), sr, 0.012) * 0.15

    def click(freq: float, gain: float) -> np.ndarray:
        n = int(0.03 * sr)
        return np.sin(2 * np.pi * freq * np.arange(n) / sr) * _env(n, sr, 0.008) * gain

    for i, tb in enumerate(beats):
        pos = i % beats_per_bar  # 0 = downbeat
        start = int(round(tb * sr))
        if style == "click":
            _add(out, click(1500.0 if pos == 0 else 1000.0, 1.0 if pos == 0 else 0.6), start)
            continue
        # キックは1拍目（4拍子なら3拍目も）、スネアはそれ以外の拍
        if pos == 0 or (beats_per_bar == 4 and pos == 2):
            _add(out, kick * (1.0 if pos == 0 else 0.8), start)
        else:
            _add(out, snare, start)
        # 8分音符のハイハット
        _add(out, hat, start)
        _add(out, hat * 0.6, int(round((tb + period / 2) * sr)))

    if style == "drums":
        bar_len = int(round(period * beats_per_bar * sr))
        for b, tdb in enumerate(downbeats):
            chord = _PROGRESSION[b % len(_PROGRESSION)]
            t = np.arange(bar_len) / sr
            pad = sum(np.sin(2 * np.pi * f * 2 * t) for f in chord) * 0.06
            pad *= np.minimum(1.0, t / 0.02) * np.exp(-t / (period * beats_per_bar))
            bass = np.sin(2 * np.pi * chord[0] / 2 * t) * np.exp(-t / 0.4) * 0.35
            _add(out, pad + bass, int(round(tdb * sr)))

    peak = float(np.max(np.abs(out))) or 1.0
    signal = (out / peak * 0.9).astype(np.float32)
    return SynthTrack(signal, sample_rate, beats, downbeats, bpm, beats_per_bar)

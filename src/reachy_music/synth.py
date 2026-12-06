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


# ---------------------------------------------------------------------------------------------
# 曲（デモ・評価用）: テンポの区間・変化、ベース・パッド・メロディつき
# ---------------------------------------------------------------------------------------------

_TRIADS = {"maj": (0, 4, 7), "min": (0, 3, 7)}
_PENTATONIC = (0, 2, 4, 7, 9)


@dataclass(frozen=True)
class Section:
    """`bars` bars at `bpm`; with `bpm_end`, the tempo changes linearly (per beat) across the section."""

    bars: int
    bpm: float
    bpm_end: float | None = None


@dataclass(frozen=True)
class SongSpec:
    name: str
    title: str
    style: str  # pop | house | waltz
    sections: tuple[Section, ...]
    beats_per_bar: int = 4
    key: int = 60  # 主音の MIDI ノート番号（60 = C4）
    progression: tuple[tuple[int, str], ...] = ((0, "maj"), (7, "maj"), (9, "min"), (5, "maj"))  # I-V-vi-IV
    seed: int = 0


@dataclass(frozen=True)
class Song:
    spec: SongSpec
    signal: np.ndarray  # mono float32
    sample_rate: int
    beats_s: np.ndarray
    downbeats_s: np.ndarray
    bpm_at_beat: np.ndarray  # 各拍の瞬間テンポ（次の拍までの間隔から）

    @property
    def seconds(self) -> float:
        return len(self.signal) / self.sample_rate


def beat_grid(sections: tuple[Section, ...], beats_per_bar: int) -> tuple[np.ndarray, np.ndarray]:
    """Beat times [s] and the tempo [BPM] of the interval starting at each beat."""
    bpms: list[float] = []
    for sec in sections:
        n = sec.bars * beats_per_bar
        end = sec.bpm if sec.bpm_end is None else sec.bpm_end
        bpms.extend(sec.bpm + (end - sec.bpm) * k / n for k in range(n))
    bpm = np.asarray(bpms, dtype=np.float64)
    beats = np.concatenate([[0.0], np.cumsum(60.0 / bpm)[:-1]])
    return beats, bpm


def _midi_hz(note: float) -> float:
    return 440.0 * 2.0 ** ((note - 69) / 12.0)


def _adsr(n: int, sr: int, attack: float, decay: float, release_at: int | None = None, release: float = 0.03) -> np.ndarray:
    t = np.arange(n) / sr
    env = np.minimum(1.0, t / max(attack, 1e-4)) * np.exp(-t / decay)
    if release_at is not None and release_at < n:
        r = np.arange(n - release_at) / sr
        env[release_at:] *= np.exp(-r / release)
    return env


class _Kit:
    """Drum and instrument sounds rendered once per song."""

    def __init__(self, sr: int, rng: np.random.Generator) -> None:
        self.sr = sr
        t = np.arange(int(0.35 * sr)) / sr
        self.kick = np.sin(2 * np.pi * (48 * t + 100 * 0.035 * (1 - np.exp(-t / 0.035)))) * _adsr(len(t), sr, 0.001, 0.16)
        n = int(0.25 * sr)
        noise = rng.standard_normal(n)
        self.snare = (np.diff(noise, prepend=0.0) * 0.35 + np.sin(2 * np.pi * 185 * np.arange(n) / sr) * 0.5) * _adsr(n, sr, 0.001, 0.07) * 0.55
        clap = np.zeros(int(0.2 * sr))
        burst = np.diff(rng.standard_normal(int(0.012 * sr)), prepend=0.0)
        for k in range(3):
            _add(clap, burst * (0.6 + 0.2 * k), int(k * 0.009 * sr))
        tail = np.diff(rng.standard_normal(len(clap)), prepend=0.0) * _adsr(len(clap), sr, 0.001, 0.05)
        _add(clap, tail * 0.5, int(0.027 * sr))
        self.clap = clap * 0.35
        hat = np.diff(rng.standard_normal(int(0.25 * sr)), prepend=0.0)
        self.hat_closed = hat[: int(0.05 * sr)] * _adsr(int(0.05 * sr), sr, 0.0005, 0.012) * 0.14
        self.hat_open = hat * _adsr(len(hat), sr, 0.001, 0.09) * 0.10
        crash = np.diff(rng.standard_normal(int(1.6 * sr)), prepend=0.0)
        self.crash = crash * _adsr(len(crash), sr, 0.002, 0.55) * 0.10

    def bass(self, note: float, dur: float) -> np.ndarray:
        n = int((dur + 0.05) * self.sr)
        t = np.arange(n) / self.sr
        f = _midi_hz(note)
        wave = sum(np.sin(2 * np.pi * f * h * t) / h for h in range(1, 6))
        return wave * _adsr(n, self.sr, 0.004, 0.5, int(dur * self.sr), 0.02) * 0.30

    def pad(self, notes: list[float], dur: float) -> np.ndarray:
        n = int((dur + 0.3) * self.sr)
        t = np.arange(n) / self.sr
        wave = np.zeros(n)
        for note in notes:
            f = _midi_hz(note)
            for detune in (0.997, 1.003):
                wave += np.sin(2 * np.pi * f * detune * t) + 0.25 * np.sin(4 * np.pi * f * detune * t)
        return wave * _adsr(n, self.sr, 0.08, 6.0, int(dur * self.sr), 0.12) * 0.025

    def pluck(self, note: float, dur: float, gain: float = 1.0) -> np.ndarray:
        n = int((dur + 0.15) * self.sr)
        t = np.arange(n) / self.sr
        f = _midi_hz(note)
        wave = np.sin(2 * np.pi * f * t) + 0.45 * np.sin(4 * np.pi * f * t) + 0.2 * np.sin(6 * np.pi * f * t)
        return wave * _adsr(n, self.sr, 0.004, 0.28, int(dur * self.sr), 0.05) * 0.16 * gain


def render_song(spec: SongSpec, sample_rate: int = 44100) -> Song:
    """Render `spec` to audio together with its ground-truth beats and downbeats."""
    if spec.style not in ("pop", "house", "waltz"):
        raise ValueError(f"unknown style: {spec.style}")
    sr, bpb = sample_rate, spec.beats_per_bar
    rng = np.random.default_rng(spec.seed)
    kit = _Kit(sr, rng)
    beats, bpm = beat_grid(spec.sections, bpb)
    periods = 60.0 / bpm
    n_total = int((beats[-1] + periods[-1] + 1.5) * sr)
    out = np.zeros(n_total, dtype=np.float64)

    def at(t: float) -> int:
        return int(round(t * sr))

    # メロディのリズム（1小節分）と音の動き（4小節分）を最初に決めて繰り返す → 曲らしく聞こえる
    steps = 2 * bpb if spec.style != "waltz" else bpb  # 8分音符（ワルツは4分音符）
    rhythm = rng.random(steps) < 0.7
    rhythm[0] = True
    contour = rng.integers(0, 6, size=(4, steps))

    n_bars = len(beats) // bpb
    for bar in range(n_bars):
        i0 = bar * bpb
        t_bar = beats[i0]
        p = periods[i0]  # この小節の拍の長さ（テンポ変化中は小節の頭の値で近似）
        bar_len = (beats[i0 + bpb] if i0 + bpb < len(beats) else beats[-1] + periods[-1]) - t_bar
        root, quality = spec.progression[bar % len(spec.progression)]
        chord = [spec.key + root + iv for iv in _TRIADS[quality]]
        bass_note = spec.key + root - 24

        if bar % 4 == 0:
            _add(out, kit.crash, at(t_bar))
        _add(out, kit.pad([c - 12 for c in chord] if spec.style != "house" else chord, bar_len), at(t_bar))

        for k in range(bpb):
            tb, pk = beats[i0 + k], periods[i0 + k]
            off = tb + pk / 2
            if spec.style == "pop":
                if k in (0, 2):
                    _add(out, kit.kick * (1.0 if k == 0 else 0.85), at(tb))
                else:
                    _add(out, kit.snare, at(tb))
                if k == 2 and bar % 2 == 1:
                    _add(out, kit.kick * 0.6, at(off))
                _add(out, kit.hat_closed * (1.0 if k else 1.2), at(tb))
                _add(out, kit.hat_closed * 0.6, at(off))
                bass = {0: (bass_note, 1.4 * pk), 1: (bass_note, 0.45 * pk), 2: (bass_note + 7, 0.9 * pk), 3: (bass_note + 12, 0.45 * pk)}
                note, dur = bass[k]
                _add(out, kit.bass(note, dur), at(tb if k != 1 else off))
            elif spec.style == "house":
                _add(out, kit.kick, at(tb))
                if k in (1, 3):
                    _add(out, kit.clap, at(tb))
                _add(out, kit.hat_open, at(off))
                _add(out, kit.hat_closed * 0.5, at(tb + pk / 4))
                _add(out, kit.hat_closed * 0.5, at(tb + 3 * pk / 4))
                _add(out, kit.bass(bass_note + (12 if k == 3 else 0), 0.4 * pk), at(off))
            else:  # waltz: ブン・チャッ・チャッ
                if k == 0:
                    _add(out, kit.kick * 0.9, at(tb))
                    _add(out, kit.bass(bass_note, 0.9 * pk), at(tb))
                else:
                    _add(out, kit.hat_closed * 1.3, at(tb))
                    for c in chord:
                        _add(out, kit.pluck(c - 12, 0.5 * pk, 0.45), at(tb))

        # メロディ（ペンタトニック。拍の頭はコードの音を優先）
        for s in range(steps):
            if not rhythm[s]:
                continue
            frac = s / steps * bpb  # 小節内の位置 [拍]
            k = int(frac)
            t_note = beats[i0 + k] + (frac - k) * periods[i0 + k]
            step = int(contour[bar % 4, s])
            if s % 2 == 0 or spec.style == "waltz":
                note = chord[step % 3] + 12 * (1 + step // 3 % 2)
            else:
                note = spec.key + 12 + _PENTATONIC[step % 5]
            dur = (p / 2 if spec.style != "waltz" else p) * 0.9
            _add(out, kit.pluck(note, dur, 1.0 if s % 2 == 0 else 0.7), at(t_note))

    # 終わり: 最後の主和音を鳴らしてフェードアウト
    t_end = beats[-1] + periods[-1]
    _add(out, kit.pad([spec.key + iv - 12 for iv in _TRIADS["maj"]], 1.2) * 1.5, at(t_end))
    fade = int(0.8 * sr)
    out[-fade:] *= np.linspace(1.0, 0.0, fade)
    out[: int(0.01 * sr)] *= np.linspace(0.0, 1.0, int(0.01 * sr))

    peak = float(np.max(np.abs(out))) or 1.0
    signal = (out / peak * 0.9).astype(np.float32)
    downbeats = beats[::bpb]
    return Song(spec, signal, sr, beats, downbeats, bpm)

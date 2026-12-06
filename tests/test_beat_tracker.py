import os
from pathlib import Path

import numpy as np
import pytest

from reachy_music.beat_tracker import BeatTracker, Metronome, estimate_grid
from reachy_music.config import MetronomeCfg, TrackerCfg
from reachy_music.synth import make_track

CFG = TrackerCfg()


def grid(period: float, window: float, offset: float = 0.05, bpb: int = 4, first_bar_pos: int = 1):
    beats = np.arange(offset, window, period)
    idx = np.arange(len(beats))
    downs = beats[(idx + first_bar_pos - 1) % bpb == 0]
    return beats, downs


@pytest.mark.parametrize("bpm", [70, 90, 120, 150, 175])
def test_period_and_reference_from_clean_grid(bpm):
    period = 60 / bpm
    beats, downs = grid(period, 10.0)
    est = estimate_grid(beats, downs, 10.0, t_end=100.0, cfg=CFG)
    assert est is not None
    assert est.bpm == pytest.approx(bpm, abs=0.5)
    # 位相基準は窓の末尾から edge_margin_s より前の、最後の拍
    expected_ref = 90.0 + beats[beats <= 10.0 - CFG.edge_margin_s][-1]
    assert est.t_beat_ref == pytest.approx(expected_ref, abs=1e-3)
    assert est.confidence > 0.9


def test_bar_position_and_meter():
    period = 0.5
    beats, downs = grid(period, 10.0, bpb=3, first_bar_pos=2)
    est = estimate_grid(beats, downs, 10.0, t_end=0.0, cfg=CFG)
    assert est.beats_per_bar == 3
    usable = beats[beats <= 10.0 - CFG.edge_margin_s]
    n = len(usable) - 1  # index of the reference beat
    assert est.bar_pos_ref == (n + 1) % 3 + 1


def test_meter_unknown_until_enough_downbeats():
    beats, downs = grid(0.5, 4.0)  # 4 s window -> only 2 downbeats
    est = estimate_grid(beats, downs, 4.0, 0.0, CFG)
    assert est is not None
    assert est.beats_per_bar == 0 and est.bar_pos_ref == 0


def test_jittered_beats_lower_confidence():
    rng = np.random.default_rng(0)
    beats, downs = grid(0.5, 10.0)
    clean = estimate_grid(beats, downs, 10.0, 0.0, CFG)
    noisy = estimate_grid(beats + rng.normal(0, 0.04, len(beats)), downs, 10.0, 0.0, CFG)
    assert noisy.confidence < clean.confidence


def test_double_time_is_folded_into_range():
    beats, downs = grid(60 / 240, 10.0)  # 240 BPM detections
    est = estimate_grid(beats, downs, 10.0, 0.0, CFG)
    assert est.bpm == pytest.approx(120, abs=0.5)
    assert est.bar_pos_ref == 0  # meter is unknown after octave correction


def test_too_few_beats_or_silence_gives_nothing():
    assert estimate_grid(np.array([1.0, 2.0]), np.array([]), 10.0, 0.0, CFG) is None
    beats, downs = grid(0.5, 10.0)
    assert estimate_grid(beats, downs, 10.0, 0.0, CFG, rms=1e-5) is None


def test_metronome_grid():
    m = Metronome(MetronomeCfg(bpm=120, beats_per_bar=4), t0=10.0)
    est = m.estimate(11.26)  # 2.52 beats after t0
    assert est.t_beat_ref == pytest.approx(11.0)
    assert est.bar_pos_ref == 3


def _checkpoint_available() -> bool:
    torch_home = Path(os.environ.get("TORCH_HOME", ""))
    return (torch_home / "hub" / "checkpoints" / "beat_this-final0.ckpt").exists()


@pytest.fixture(scope="module")
def beat_this_backend():
    from reachy_music.beat_backends.beat_this_backend import BeatThisBackend

    return BeatThisBackend(device="cpu")


@pytest.mark.skipif(not _checkpoint_available(), reason="beat_this checkpoint not downloaded")
@pytest.mark.parametrize("bpm,bpb", [(90, 4), (120, 4), (150, 4), (100, 3)])
def test_beat_this_on_synthetic_music(beat_this_backend, bpm, bpb):
    tr = make_track(bpm=bpm, beats_per_bar=bpb, seconds=10.0, sample_rate=16000)
    tracker = BeatTracker(beat_this_backend, CFG, 16000)
    est = tracker.process(tr.signal, t_end=10.0, now=10.0)
    assert est is not None
    assert est.bpm == pytest.approx(bpm, abs=5)
    # 位相基準が本当の拍の格子から 50ms 以内
    period = 60 / bpm
    k = round(est.t_beat_ref / period)
    assert abs(est.t_beat_ref - k * period) < 0.05
    assert est.beats_per_bar == bpb
    assert est.bar_pos_ref == k % bpb + 1


class _RecordingBackend:
    """Fake backend that remembers the level of what it was given and returns a 120 BPM grid."""

    def __init__(self) -> None:
        self.rms_seen: float | None = None

    def infer(self, audio, sr):  # noqa: ANN001
        self.rms_seen = float(np.sqrt(np.mean(np.square(audio, dtype=np.float64))))
        return grid(0.5, len(audio) / sr)

    def warmup(self, sr) -> None:  # noqa: ANN001
        pass


def test_quiet_input_is_normalized_before_inference():
    backend = _RecordingBackend()
    tracker = BeatTracker(backend, CFG, 16000)
    rng = np.random.default_rng(0)
    quiet = (0.0015 * rng.standard_normal(16000 * 10)).astype(np.float32)  # Mac のマイク程度の音量
    est = tracker.process(quiet, t_end=10.0, now=10.0)
    assert est is not None
    assert backend.rms_seen == pytest.approx(CFG.target_rms, rel=0.01)


def test_gain_is_capped():
    backend = _RecordingBackend()
    tracker = BeatTracker(backend, CFG, 16000)
    level = 0.0004  # min_rms (0.0003) より大きいが、target_rms まで上げると 125 倍 (> 40 dB) になる
    tracker.process(np.full(16000 * 10, level, dtype=np.float32), t_end=10.0, now=10.0)
    assert backend.rms_seen == pytest.approx(level * 10 ** (CFG.max_gain_db / 20), rel=0.01)


@pytest.mark.skipif(not _checkpoint_available(), reason="beat_this checkpoint not downloaded")
def test_beat_this_on_quiet_noisy_music(beat_this_backend):
    """Music at the level the Mac microphone picked up (rms ~0.0016) with room noise still tracks."""
    tr = make_track(bpm=110, beats_per_bar=4, seconds=10.0, sample_rate=16000)
    sig = tr.signal / np.sqrt(np.mean(tr.signal**2)) * 0.0016
    sig = (sig + 0.0005 * np.random.default_rng(0).standard_normal(len(sig))).astype(np.float32)
    est = BeatTracker(beat_this_backend, CFG, 16000).process(sig, t_end=10.0, now=10.0)
    assert est is not None
    assert est.bpm == pytest.approx(110, abs=2)
    assert est.confidence > 0.5


def test_quadratic_fit_follows_accelerando():
    """Beats speeding up 100 -> 140 BPM: the quadratic fit reports the tempo at the end of the window."""
    from reachy_music.synth import Section, beat_grid

    beats, bpm = beat_grid((Section(10, 100, 140),), 4)
    window_end = 12.0
    rel = beats[beats < window_end - 0.05]
    cfg_lin, cfg_quad = TrackerCfg(tempo_fit="linear"), TrackerCfg(tempo_fit="quadratic")
    lin = estimate_grid(rel, np.array([]), window_end, window_end, cfg_lin)
    quad = estimate_grid(rel, np.array([]), window_end, window_end, cfg_quad)
    ref = rel[rel <= window_end - cfg_quad.edge_margin_s][-1]
    true_bpm = float(bpm[np.flatnonzero(beats == ref)[0]])
    assert abs(quad.bpm - true_bpm) < 1.0
    assert abs(lin.bpm - true_bpm) > 3.0  # the window average lags behind
    # テンポが拍ごとに一定量変わる格子は厳密な2次式ではないので、数 ms の誤差は許す
    assert quad.t_beat_ref == pytest.approx(ref, abs=0.010)
    assert abs(quad.t_beat_ref - ref) < abs(lin.t_beat_ref - ref)


def test_quadratic_fit_equals_linear_on_steady_tempo():
    beats, downs = grid(0.5, 10.0)
    lin = estimate_grid(beats, downs, 10.0, 0.0, TrackerCfg(tempo_fit="linear"))
    quad = estimate_grid(beats, downs, 10.0, 0.0, TrackerCfg(tempo_fit="quadratic"))
    assert quad.period_s == pytest.approx(lin.period_s, abs=1e-6)
    assert quad.t_beat_ref == pytest.approx(lin.t_beat_ref, abs=1e-6)

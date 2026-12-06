import numpy as np
import pytest

from reachy_music.synth import Section, SongSpec, beat_grid, render_song


def test_beat_grid_constant_and_ramp():
    beats, bpm = beat_grid((Section(2, 120), Section(1, 60, 90)), 4)
    assert len(beats) == 12
    assert np.allclose(np.diff(beats[:9]), 0.5)  # 8 beats at 120 BPM, then the ramp starts at 60
    assert bpm[8] == pytest.approx(60.0)
    assert bpm[-1] == pytest.approx(60.0 + 30.0 * 3 / 4)
    assert np.all(np.diff(bpm[8:]) > 0)


@pytest.mark.parametrize("style,bpb", [("pop", 4), ("house", 4), ("waltz", 3)])
def test_render_song_shapes(style, bpb):
    spec = SongSpec("t", "t", style, (Section(4, 120),), beats_per_bar=bpb)
    song = render_song(spec, sample_rate=16000)
    assert len(song.beats_s) == 4 * bpb
    assert np.allclose(song.downbeats_s, song.beats_s[::bpb])
    assert song.seconds > song.beats_s[-1] + 0.5
    assert np.max(np.abs(song.signal)) <= 0.9 + 1e-6
    assert song.signal.dtype == np.float32


def test_render_song_is_deterministic():
    spec = SongSpec("t", "t", "pop", (Section(2, 100),), seed=7)
    a, b = render_song(spec, 16000), render_song(spec, 16000)
    assert np.array_equal(a.signal, b.signal)


def test_unknown_style_rejected():
    with pytest.raises(ValueError):
        render_song(SongSpec("t", "t", "polka", (Section(1, 100),)))

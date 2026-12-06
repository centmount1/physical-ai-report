"""動画づくり（tools/make_video.py）: カメラの音声の中で、曲がどこから始まるかを見つける。"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
mv = pytest.importorskip("make_video")

SR = 16000


def test_song_start_is_found_in_noisy_camera_audio():
    rng = np.random.default_rng(2)
    song = np.zeros(SR * 20, dtype=np.float32)
    t = 0.2
    while t < 19.5:  # 拍のように規則的な音と、ときどき入るずれた音
        i = int(t * SR)
        song[i:i + 300] += np.exp(-np.arange(300) / 60.0).astype(np.float32) * rng.choice([-1, 1], 300)
        t += 0.5 if rng.random() < 0.8 else 0.37
    delay = 3.217
    cam = np.zeros(SR * 30, dtype=np.float32)
    d = int(delay * SR)
    cam[d:d + len(song)] = 0.3 * song
    cam += 0.02 * rng.standard_normal(len(cam)).astype(np.float32)  # 部屋の雑音・モーター音
    start, clarity = mv.find_song_start(cam, song, SR)
    assert start == pytest.approx(delay, abs=0.005)
    assert clarity > 1.0

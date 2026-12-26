"""ロボットのマイクで失われた音声を、時刻（PTS）を見て無音で埋める（reachy_music.audio_timing）。"""

import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from reachy_music.audio_sources import ReachyMicSource  # noqa: E402
from reachy_music.audio_timing import GapFiller  # noqa: E402
from reachy_music.config import AudioCfg  # noqa: E402
from reachy_music.ring_buffer import RingBuffer  # noqa: E402

SR = 16000
PACKET = 320  # 20 ms


def packets(n: int, channels: int = 2, start_s: float = 5.0):
    """(data, pts) like the WebRTC appsink delivers: 20 ms of stereo float32 per buffer, sample k = value k."""
    for i in range(n):
        k = np.arange(i * PACKET, (i + 1) * PACKET, dtype=np.float32)
        yield np.repeat(k[:, None], channels, axis=1), start_s + i * PACKET / SR


def test_contiguous_audio_passes_through():
    gf = GapFiller(SR)
    out = np.concatenate([gf.push(d, pts) for d, pts in packets(50)])
    assert out.shape == (50 * PACKET, 2)
    assert np.array_equal(out[:, 0], np.arange(50 * PACKET))
    assert gf.stats.gaps == 0 and gf.stats.overlaps == 0


def test_lost_packets_become_silence_of_the_same_length():
    gf = GapFiller(SR)
    lost = {10, 30, 31, 32}  # 1つだけと、3つ続けての抜け
    out = np.concatenate([gf.push(d, pts) for i, (d, pts) in enumerate(packets(60)) if i not in lost])
    assert len(out) == 60 * PACKET  # サンプル数 = 経過時間
    for i in range(60):
        seg = out[i * PACKET:(i + 1) * PACKET, 0]
        expected = np.zeros(PACKET) if i in lost else np.arange(i * PACKET, (i + 1) * PACKET)
        assert np.array_equal(seg, expected)
    assert gf.stats.gaps == 2
    assert gf.stats.gap_s == pytest.approx(4 * PACKET / SR)
    assert gf.stats.loss_ratio == pytest.approx(4 / 60)


def test_small_timestamp_jitter_is_ignored_and_does_not_accumulate():
    gf = GapFiller(SR, tolerance_s=0.008)
    rng = np.random.default_rng(0)
    out = [gf.push(d, pts + rng.uniform(-0.004, 0.004)) for d, pts in packets(200)]
    assert sum(len(o) for o in out) == 200 * PACKET
    assert gf.stats.gaps == 0 and gf.stats.overlaps == 0


def test_overlap_is_dropped_and_big_jumps_resync_without_filling():
    gf = GapFiller(SR, max_fill_s=2.0)
    chunks = list(packets(10))
    out = [gf.push(d, p) for d, p in chunks]
    # 同じ時刻のバッファがもう一度来たら捨てる
    again = gf.push(*chunks[-1])
    assert len(again) == 0 and gf.stats.overlaps == 1
    # 5 秒の空白（再接続など）は無音で埋めずに合わせ直す
    d, p = chunks[0]
    out.append(gf.push(d, p + 10 * PACKET / SR + 5.0))
    assert gf.stats.resyncs == 1 and sum(len(o) for o in out) == 11 * PACKET


def test_buffers_without_timestamps_are_appended():
    gf = GapFiller(SR)
    out = [gf.push(d, None) for d, _ in packets(5)]
    assert sum(len(o) for o in out) == 5 * PACKET and gf.stats.no_pts == 5


class FakeBridge:
    """Delivers 20 ms packets with timestamps, losing some of them, as fast as they are asked for."""

    def __init__(self, n: int, lost: set[int]) -> None:
        self._chunks = [c for i, c in enumerate(packets(n)) if i not in lost]
        self.done = threading.Event()

    def start_audio(self) -> int:
        return SR

    def read_audio(self):
        if not self._chunks:
            self.done.set()
            return None
        return self._chunks.pop(0)

    def stop_audio(self) -> None:
        pass


@pytest.mark.parametrize("fill", [True, False])
def test_robot_mic_source_keeps_the_time_axis(fill):
    bridge = FakeBridge(100, lost={20, 50, 51, 80})
    ring = RingBuffer(5.0, SR)
    src = ReachyMicSource(AudioCfg(source="reachy", fill_gaps=fill), bridge)
    src.tap = []
    src.start(ring)
    assert bridge.done.wait(5.0)
    time.sleep(0.05)
    src.stop()
    audio, _ = ring.latest(5.0)
    assert len(audio) == (100 if fill else 96) * PACKET
    assert sum(len(x) for x in src.tap) == len(audio)  # --save-audio で保存する音も同じ


def test_lossy_stream_simulation():
    """tools/eval_offline.py --drop: compress shortens what has arrived by time t, fill keeps it."""
    ev = pytest.importorskip("eval_offline")
    audio = np.arange(SR * 4, dtype=np.float32)
    comp = ev.LossyStream(audio, SR, 0.1, "compress", seed=3)
    fill = ev.LossyStream(audio, SR, 0.1, "fill", seed=3)
    k = int(comp.dropped.sum())
    assert k > 0 and np.array_equal(comp.dropped, fill.dropped)
    assert len(comp.audio) == len(audio) - k * PACKET and len(fill.audio) == len(audio)
    assert fill.received_until(4.0) == len(audio)
    assert comp.received_until(4.0) == len(audio) - k * PACKET
    i = int(np.flatnonzero(fill.dropped)[0])
    assert not fill.audio[i * PACKET:(i + 1) * PACKET].any()
    assert comp.received_until(2.0) == (np.count_nonzero(~comp.dropped[:100])) * PACKET

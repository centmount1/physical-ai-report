import numpy as np

from reachy_music.ring_buffer import RingBuffer


def test_latest_returns_time_ordered_tail_across_wraparound():
    rb = RingBuffer(seconds=1.0, sample_rate=10)  # 10 samples
    rb.write(np.arange(7), t_end=1.0)
    rb.write(np.arange(7, 13), t_end=2.0)
    out, t_end = rb.latest(1.0)
    assert t_end == 2.0
    assert out.tolist() == list(range(3, 13))
    out, _ = rb.latest(0.4)
    assert out.tolist() == [9, 10, 11, 12]


def test_partial_fill_and_clear():
    rb = RingBuffer(seconds=1.0, sample_rate=10)
    assert rb.latest(1.0)[1] is None
    rb.write(np.ones(3), t_end=0.5)
    out, _ = rb.latest(1.0)
    assert len(out) == 3
    rb.clear()
    assert len(rb.latest(1.0)[0]) == 0

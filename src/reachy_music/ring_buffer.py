"""Thread-safe mono audio ring buffer that remembers when its newest sample was captured."""

from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    def __init__(self, seconds: float, sample_rate: int) -> None:
        self.sample_rate = sample_rate
        self._size = int(seconds * sample_rate)
        self._buf = np.zeros(self._size, dtype=np.float32)
        self._pos = 0  # next write index
        self._filled = 0
        self._t_end: float | None = None
        self._lock = threading.Lock()

    def write(self, chunk: np.ndarray, t_end: float) -> None:
        """Append mono samples; `t_end` is the monotonic time of the last sample in `chunk`."""
        data = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if len(data) == 0:
            return
        if len(data) > self._size:
            data = data[-self._size :]
        with self._lock:
            n = len(data)
            first = min(n, self._size - self._pos)
            self._buf[self._pos : self._pos + first] = data[:first]
            if first < n:
                self._buf[: n - first] = data[first:]
            self._pos = (self._pos + n) % self._size
            self._filled = min(self._size, self._filled + n)
            self._t_end = t_end

    def latest(self, seconds: float) -> tuple[np.ndarray, float | None]:
        """Return (up to) the last `seconds` of audio in time order and the time of its last sample."""
        with self._lock:
            n = min(self._filled, int(seconds * self.sample_rate))
            start = (self._pos - n) % self._size
            if start + n <= self._size:
                out = self._buf[start : start + n].copy()
            else:
                out = np.concatenate([self._buf[start:], self._buf[: (start + n) - self._size]])
            return out, self._t_end

    def clear(self) -> None:
        with self._lock:
            self._pos = 0
            self._filled = 0
            self._t_end = None

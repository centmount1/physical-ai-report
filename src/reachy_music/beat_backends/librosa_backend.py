"""librosa onset/dynamic-programming beat tracker. Non-AI baseline for comparison only.

`uv sync --extra baseline` で librosa を入れたときだけ使える。ダウンビートは出せない。
"""

from __future__ import annotations

import numpy as np

from reachy_music.beat_backends.base import BeatBackend


class LibrosaBackend(BeatBackend):
    name = "librosa"

    def __init__(self) -> None:
        try:
            import librosa
        except ImportError as exc:  # pragma: no cover - depends on optional extra
            raise RuntimeError("librosa is not installed: run `uv sync --extra baseline`") from exc
        self._librosa = librosa

    def infer(self, audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
        _, frames = self._librosa.beat.beat_track(y=np.asarray(audio, dtype=np.float32), sr=sample_rate)
        beats = self._librosa.frames_to_time(frames, sr=sample_rate)
        return np.asarray(beats, dtype=np.float64), np.zeros(0)

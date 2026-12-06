"""beat_this (CPJKU, ISMIR 2024): neural beat and downbeat tracking. This is the AI part of the project."""

from __future__ import annotations

import logging

import numpy as np

from reachy_music.beat_backends.base import BeatBackend

log = logging.getLogger(__name__)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


class BeatThisBackend(BeatBackend):
    name = "beat_this"

    def __init__(self, checkpoint: str = "final0", device: str = "auto") -> None:
        from beat_this.inference import Audio2Beats

        self.device = resolve_device(device)
        log.info("loading beat_this checkpoint=%s on %s", checkpoint, self.device)
        self._model = Audio2Beats(checkpoint_path=checkpoint, device=self.device, dbn=False)

    def infer(self, audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
        beats, downbeats = self._model(np.asarray(audio, dtype=np.float32), sample_rate)
        return np.asarray(beats, dtype=np.float64), np.asarray(downbeats, dtype=np.float64)

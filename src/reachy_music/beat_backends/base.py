"""Common interface for beat/downbeat detectors."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np


class BeatBackend(ABC):
    """Detect beats and downbeats in a mono audio window.

    Returns two arrays of times in seconds, relative to the start of the window.
    Backends that cannot detect downbeats return an empty downbeat array.
    """

    name: str = "base"

    @abstractmethod
    def infer(self, audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]: ...

    def warmup(self, sample_rate: int) -> None:
        """Run once on silence so the first real inference is not slow."""
        self.infer(np.zeros(int(sample_rate * 4), dtype=np.float32), sample_rate)

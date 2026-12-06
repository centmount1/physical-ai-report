"""Beat detection backends. The import is lazy so torch is loaded only when the backend is built."""

from __future__ import annotations

from reachy_music.beat_backends.base import BeatBackend
from reachy_music.config import TrackerCfg


def make_backend(cfg: TrackerCfg) -> BeatBackend:
    if cfg.backend == "beat_this":
        from reachy_music.beat_backends.beat_this_backend import BeatThisBackend

        return BeatThisBackend(checkpoint=cfg.checkpoint, device=cfg.device)
    raise ValueError(f"unknown beat backend: {cfg.backend}")


__all__ = ["BeatBackend", "make_backend"]

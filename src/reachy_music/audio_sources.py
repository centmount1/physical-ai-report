"""Audio inputs that feed the ring buffer: a file (optionally played on the Mac), the Mac microphone,
or the robot microphone (through the RobotBridge).

どの音源も 16kHz モノラル float32 に揃え、「最後のサンプルが鳴った・録られた時刻（monotonic）」と一緒に
リングバッファへ書き込む。これで推論結果の拍時刻を制御ループの時計に正しく対応づけられる。
"""

from __future__ import annotations

import logging
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from reachy_music.audio_timing import GapFiller
from reachy_music.config import AudioCfg
from reachy_music.ring_buffer import RingBuffer
from reachy_music.robot_bridge import RobotBridge

log = logging.getLogger(__name__)


def _stream_offset(stream_time: float, current_time: float, fallback: float) -> float:
    """Seconds between PortAudio's 'now' and the buffer's DAC/ADC time, with a sane fallback."""
    if current_time > 0 and stream_time > 0:
        offset = stream_time - current_time
        if -1.0 < offset < 1.0:
            return offset
    return fallback


class AudioSource(ABC):
    def __init__(self) -> None:
        self.finished = threading.Event()
        # マイクの音を全部とっておく（reachy-music --save-audio）。None なら保存しない
        self.tap: list[np.ndarray] | None = None
        self.tap_t_end: float | None = None  # とっておいた最後のサンプルの時刻（monotonic、入力の遅れは補正済み）

    def _keep(self, mono: np.ndarray, t_end: float) -> None:
        if self.tap is not None:
            self.tap.append(np.array(mono, dtype=np.float32))
            self.tap_t_end = t_end

    @abstractmethod
    def start(self, ring: RingBuffer) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...


class FileSource(AudioSource):
    """Stream an audio file in real time. With `play`, the Mac plays it and its clock paces the analysis."""

    def __init__(self, cfg: AudioCfg) -> None:
        super().__init__()
        import soundfile as sf
        import soxr

        path = Path(cfg.file.path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"audio file not found: {path}")
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        data = data[int(cfg.file.start_s * sr) :]
        self.cfg = cfg
        self.play = cfg.file.play
        self.file_rate = int(sr)
        self.playback = np.ascontiguousarray(data)
        self.analysis = soxr.resample(data.mean(axis=1), sr, cfg.sample_rate).astype(np.float32)
        self.duration_s = len(data) / sr
        self._ratio = cfg.sample_rate / sr
        self._pos = 0
        self._stream = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        log.info("audio file %s: %.1f s at %d Hz (play=%s)", path.name, self.duration_s, sr, self.play)

    def _write_span(self, ring: RingBuffer, start: int, end: int, t_end: float) -> None:
        i0 = int(start * self._ratio)
        i1 = int(end * self._ratio)
        if i1 > i0:
            ring.write(self.analysis[i0:i1], t_end)

    def start(self, ring: RingBuffer) -> None:
        if self.play:
            self._start_playback(ring)
        else:
            self._thread = threading.Thread(target=self._paced_loop, args=(ring,), daemon=True, name="file-source")
            self._thread.start()

    def _start_playback(self, ring: RingBuffer) -> None:
        import sounddevice as sd

        def callback(outdata, frames, time_info, status) -> None:  # noqa: ANN001 - PortAudio callback
            if status:
                log.debug("playback status: %s", status)
            start = self._pos
            end = min(start + frames, len(self.playback))
            n = end - start
            outdata[:n] = self.playback[start:end]
            outdata[n:] = 0
            offset = _stream_offset(
                time_info.outputBufferDacTime, time_info.currentTime, float(self._stream.latency or 0.0)
            )
            # この区間の最後のサンプルがスピーカーから鳴る時刻
            t_end = time.monotonic() + offset + n / self.file_rate
            self._write_span(ring, start, end, t_end)
            self._pos = end
            if end >= len(self.playback):
                self.finished.set()
                raise sd.CallbackStop

        self._stream = sd.OutputStream(
            samplerate=self.file_rate,
            channels=self.playback.shape[1],
            dtype="float32",
            blocksize=int(self.file_rate * 0.02),
            callback=callback,
        )
        self._stream.start()

    def _paced_loop(self, ring: RingBuffer) -> None:
        chunk = max(1, int(self.cfg.chunk_s * self.file_rate))
        t0 = time.monotonic()
        while not self._stop.is_set() and self._pos < len(self.playback):
            end = min(self._pos + chunk, len(self.playback))
            t_end = t0 + end / self.file_rate
            delay = t_end - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            self._write_span(ring, self._pos, end, t_end)
            self._pos = end
        self.finished.set()

    def stop(self) -> None:
        self._stop.set()
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        if self._thread is not None:
            self._thread.join(timeout=1.0)


class HostMicSource(AudioSource):
    """The Mac's microphone through PortAudio (sounddevice). macOS asks for microphone permission once."""

    def __init__(self, cfg: AudioCfg) -> None:
        super().__init__()
        self.cfg = cfg
        self._stream = None

    def start(self, ring: RingBuffer) -> None:
        import sounddevice as sd

        sr = self.cfg.sample_rate

        def callback(indata, frames, time_info, status) -> None:  # noqa: ANN001 - PortAudio callback
            if status:
                log.debug("mic status: %s", status)
            offset = _stream_offset(
                time_info.inputBufferAdcTime, time_info.currentTime, -float(self._stream.latency or 0.0)
            )
            # 最後のサンプルが録音された時刻
            t_end = time.monotonic() + offset + (frames - 1) / sr - self.cfg.input_latency_s
            ring.write(indata[:, 0].copy(), t_end)
            self._keep(indata[:, 0], t_end)

        self._stream = sd.InputStream(
            samplerate=sr,
            channels=1,
            dtype="float32",
            blocksize=int(sr * self.cfg.chunk_s),
            device=self.cfg.host_mic.device,
            callback=callback,
        )
        self._stream.start()
        log.info("recording from the Mac microphone (%s)", self._stream.device)

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None


class ReachyMicSource(AudioSource):
    """The robot's microphone array, read through the RobotBridge (WebRTC for the Wireless robot).

    Wi-Fi で失われたパケットの分は、バッファの時刻（PTS）を見て無音で埋められる（audio.fill_gaps）。
    埋めないと音声の時間が縮み、BPM が高めに出て拍の位置もずれていく。ただし受信バッファを 80 ms に
    広げればほとんど欠けず、PTS の揺れのため埋めるとかえってずれるので、既定では埋めない（reachy_music.audio_timing）。
    """

    STATS_EVERY_S = 10.0

    def __init__(self, cfg: AudioCfg, bridge: RobotBridge) -> None:
        super().__init__()
        self.cfg = cfg
        self.bridge = bridge
        self.gaps: GapFiller | None = None
        self.trace = False  # True: バッファごとの時刻を記録する（tools/mic_check.py の診断用）
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self, ring: RingBuffer) -> None:
        in_rate = self.bridge.start_audio()
        self.gaps = GapFiller(in_rate, fill=self.cfg.fill_gaps, trace=self.trace)
        log.info("recording from the robot microphone at %d Hz (fill gaps: %s)", in_rate, self.cfg.fill_gaps)
        self._thread = threading.Thread(target=self._loop, args=(ring, in_rate), daemon=True, name="reachy-mic")
        self._thread.start()

    def _loop(self, ring: RingBuffer, in_rate: int) -> None:
        import soxr

        resampler = None
        if in_rate != self.cfg.sample_rate:
            resampler = soxr.ResampleStream(in_rate, self.cfg.sample_rate, 1, dtype="float32")
        next_stats = time.monotonic() + self.STATS_EVERY_S
        last_gaps = 0
        while not self._stop.is_set():
            try:
                chunk = self.bridge.read_audio()
            except Exception:
                log.exception("robot microphone read failed")
                time.sleep(0.1)
                continue
            if chunk is None or len(chunk[0]) == 0:
                time.sleep(0.005)
                continue
            t_arrival = time.monotonic()
            data, pts_s = chunk
            data = np.asarray(data, dtype=np.float32)
            if self.gaps is not None:
                data = self.gaps.push(data, pts_s)
                if t_arrival >= next_stats:
                    next_stats = t_arrival + self.STATS_EVERY_S
                    if self.gaps.stats.gaps != last_gaps:
                        last_gaps = self.gaps.stats.gaps
                        log.info("robot microphone: %s", self.gaps.summary())
            mono = data.mean(axis=1) if data.ndim == 2 else data
            if resampler is not None:
                mono = resampler.resample_chunk(mono)
            # 最後のサンプルが Mac に届いた時刻。そこから入力経路の遅れ（実測）を引く
            ring.write(mono, t_arrival - self.cfg.input_latency_s)
            self._keep(mono, t_arrival - self.cfg.input_latency_s)

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        self.bridge.stop_audio()
        if self.gaps is not None:
            log.info("robot microphone: %s", self.gaps.summary())


def make_audio_source(cfg: AudioCfg, bridge: RobotBridge | None = None) -> AudioSource:
    if cfg.source == "file":
        return FileSource(cfg)
    if cfg.source == "host_mic":
        return HostMicSource(cfg)
    if cfg.source == "reachy":
        if bridge is None:
            raise ValueError("the reachy audio source needs a robot bridge")
        return ReachyMicSource(cfg, bridge)
    raise ValueError(f"unknown audio source: {cfg.source}")

"""The only place that talks to the Reachy Mini SDK (`reachy_mini`).

他のモジュールは SDK を import しない。これにより dry-run と単体テストができる。
ロボットのマイク音声も、このブリッジ経由で取得する。
"""

from __future__ import annotations

import logging
import time
from typing import Protocol

import numpy as np

from reachy_music.config import RobotCfg
from reachy_music.types import NEUTRAL, MotionTarget

log = logging.getLogger(__name__)


class RobotBridge(Protocol):
    def connect(self) -> None: ...
    def start(self) -> None: ...
    def send(self, target: MotionTarget) -> None: ...
    def goto(self, target: MotionTarget, duration: float) -> None: ...
    def read_head_pose(self) -> np.ndarray | None: ...
    def stop(self) -> None: ...
    def close(self) -> None: ...
    # robot microphone (only the real robot / sim with media provide it)
    def start_audio(self) -> int: ...
    def read_audio(self) -> tuple[np.ndarray, float | None] | None: ...
    def stop_audio(self) -> None: ...


class DryRunBridge:
    """Logs commands instead of moving anything."""

    def __init__(self, log_every: int = 50) -> None:
        self.sent = 0
        self.last: MotionTarget | None = None
        self._log_every = log_every

    def connect(self) -> None:
        log.info("dry-run: no robot connected")

    def start(self) -> None:
        log.info("dry-run: start")

    def send(self, target: MotionTarget) -> None:
        self.sent += 1
        self.last = target
        if self._log_every and self.sent % self._log_every == 0:
            log.debug("dry-run target: %s", target)

    def goto(self, target: MotionTarget, duration: float) -> None:
        self.last = target

    def read_head_pose(self) -> np.ndarray | None:
        return None

    def stop(self) -> None:
        log.info("dry-run: stop after %d commands", self.sent)

    def close(self) -> None:
        pass

    def start_audio(self) -> int:
        raise RuntimeError("dry-run bridge has no microphone; use --audio file or host_mic")

    def read_audio(self) -> tuple[np.ndarray, float | None] | None:
        return None

    def stop_audio(self) -> None:
        pass


_GST_CLOCK_TIME_NONE = 2**64 - 1


class ReachyBridge:
    """Reachy Mini over the SDK: `sim` connects to a local daemon, `real` to the robot over Wi-Fi."""

    def __init__(self, cfg: RobotCfg, use_media: bool = False) -> None:
        if cfg.mode not in ("sim", "real"):
            raise ValueError(f"ReachyBridge needs mode sim or real, got {cfg.mode}")
        self.cfg = cfg
        self.use_media = use_media
        self._mini = None
        self._create_head_pose = None
        self._audio_sink = None
        self._audio_channels = 2

    def connect(self) -> None:
        from reachy_mini import ReachyMini
        from reachy_mini.utils import create_head_pose

        self._create_head_pose = create_head_pose
        kwargs: dict = {"automatic_body_yaw": False, "media_backend": "default" if self.use_media else "no_media"}
        if self.cfg.mode == "sim":
            kwargs["connection_mode"] = "localhost_only"
        else:
            kwargs.update(host=self.cfg.host, connection_mode="network")
        if self.use_media:
            self._set_default_webrtc_latency()
        log.info("connecting to Reachy Mini (%s)", self.cfg.mode)
        self._mini = ReachyMini(**kwargs)
        if self.use_media:
            self._apply_webrtc_latency()

    # ------------------------------------------------------------------ WebRTC receive buffer
    # SDK の受信バッファ（webrtcbin の latency）は 10 ms。Wi-Fi ではパケットが間に合わずに捨てられるので、
    # robot.webrtc_latency_ms で広げる。SDK の設定ファイル（~/Library 以下）は書き換えず、このプロセスの中だけで変える。
    def _set_default_webrtc_latency(self) -> None:
        ms = self.cfg.webrtc_latency_ms
        if ms is None:
            return
        try:
            from reachy_mini.media import webrtc_client_gstreamer as wc
        except Exception:  # GStreamer が無い環境など。メディアなしの接続には影響しない
            return
        wc.DEFAULT_WEBRTCBIN_LATENCY_MS = int(ms)  # SDK の設定ファイルに値がなければ、これが使われる

    def _apply_webrtc_latency(self) -> None:
        """Override the latency on the client that was just created (also wins over the SDK's config file)."""
        ms = self.cfg.webrtc_latency_ms
        audio = getattr(self._mini.media, "audio", None)
        if ms is None or audio is None or not hasattr(audio, "_webrtcbin_latency_ms"):
            return
        audio._webrtcbin_latency_ms = int(ms)  # まだ接続の途中なら、つながったときにこの値が使われる
        webrtcbin = getattr(audio, "_webrtcbin", None)
        if webrtcbin is not None:  # もうつながっていたら、受信バッファに直接設定する
            webrtcbin.set_property("latency", int(ms))
        log.info("WebRTC receive buffer: %d ms", int(ms))

    def _pose(self, t: MotionTarget) -> np.ndarray:
        assert self._create_head_pose is not None
        return self._create_head_pose(
            x=t.x_mm, y=t.y_mm, z=t.z_mm, roll=t.roll_deg, pitch=t.pitch_deg, yaw=t.yaw_deg, mm=True, degrees=True
        )

    def goto(self, t: MotionTarget, duration: float) -> None:
        self._mini.goto_target(
            head=self._pose(t),
            antennas=[t.antenna_right_rad, t.antenna_left_rad],
            duration=duration,
            body_yaw=t.body_yaw_rad,
        )

    def start(self) -> None:
        # 実機は起動直後モーターが無効（脱力）なので、先に有効にする
        self._mini.enable_motors()
        if self.cfg.wake_on_start:
            self._mini.wake_up()
        self.goto(NEUTRAL, self.cfg.transition_s)

    def send(self, target: MotionTarget) -> None:
        self._mini.set_target(
            head=self._pose(target),
            antennas=[target.antenna_right_rad, target.antenna_left_rad],
            body_yaw=target.body_yaw_rad,
        )

    def read_head_pose(self) -> np.ndarray | None:
        return np.asarray(self._mini.get_current_head_pose())

    def read_joints(self) -> np.ndarray:
        """Measured head joints [body_yaw, stewart_1..6] in rad (diagnostics; bypasses the daemon's FK)."""
        head, _antennas = self._mini.get_current_joint_positions()
        return np.asarray(head, dtype=np.float64)

    def stop(self) -> None:
        if self._mini is None:
            return
        try:
            self.goto(NEUTRAL, self.cfg.transition_s)
            if self.cfg.sleep_on_exit:
                self._mini.goto_sleep()
                if self.cfg.disable_motors_on_exit:
                    self._mini.disable_motors()
        except Exception:
            log.exception("failed to move the robot to its rest pose")

    def close(self) -> None:
        if self._mini is not None:
            try:
                self._mini.__exit__(None, None, None)
            except Exception:
                log.exception("error while disconnecting")
            self._mini = None

    # ------------------------------------------------------------------ microphone
    def start_audio(self) -> int:
        if not self.use_media:
            raise RuntimeError("ReachyBridge was created without media")
        self._mini.media.start_recording()
        time.sleep(0.2)
        audio = getattr(self._mini.media, "audio", None)
        # SDK の get_audio_sample() は時刻（PTS）を返さないので、同じ appsink から時刻つきで取り出す
        self._audio_sink = getattr(audio, "_appsink_audio", None)
        self._audio_channels = int(getattr(audio, "CHANNELS", 2))
        if self._audio_sink is None:
            log.warning("audio timestamps unavailable: lost packets cannot be filled with silence")
        return int(self._mini.media.get_input_audio_samplerate())

    def read_audio(self) -> tuple[np.ndarray, float | None] | None:
        """The next chunk (float32, one row per frame) and its timestamp in seconds (None if unknown)."""
        if self._audio_sink is None:
            data = self._mini.media.get_audio_sample()
            return None if data is None else (data, None)
        sample = self._audio_sink.try_pull_sample(20_000_000)  # 最大 20 ms 待つ（SDK と同じ）
        if sample is None:
            return None
        buf = sample.get_buffer()
        if buf is None:
            return None
        data = np.frombuffer(buf.extract_dup(0, buf.get_size()), dtype=np.float32).reshape(-1, self._audio_channels)
        pts = buf.pts
        return data, (None if pts is None or pts == _GST_CLOCK_TIME_NONE else pts / 1e9)

    def stop_audio(self) -> None:
        try:
            self._mini.media.stop_recording()
        except Exception:
            log.exception("failed to stop recording")


def make_bridge(cfg: RobotCfg, use_media: bool = False) -> RobotBridge:
    if cfg.mode == "dry":
        return DryRunBridge()
    return ReachyBridge(cfg, use_media=use_media)

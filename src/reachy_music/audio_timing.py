"""Keep the robot-microphone stream on the right time axis when audio is lost on the way.

ロボットのマイクは WebRTC（Opus、20 ms ごとのパケット）で Mac に届く。Wi-Fi でパケットが遅れて
受信バッファの締め切りに間に合わないと、その 20 ms は捨てられる。届いた分だけをつなげると
音声の時間が縮み（12 秒で 0.2 秒ほど）、BPM が高めに出て、拍の位置もずれていく。

GStreamer のバッファには時刻（PTS）が付いているので、前のバッファから予想される時刻より先の
時刻で届いたら、その差を無音で埋める。これで「サンプル数 = 経過時間」が保たれる。

ただし実機で調べると（2026-12-06）、この PTS は受信側が到着に合わせて付け直した時刻で、サンプルの時計としては
揺れる（接続直後は 20 ms のバッファで 15 ms しか進まない、欠けていないのに 50〜60 ms 飛ぶ、など）。
受信バッファが 10 ms で本当に欠けるときは埋めたほうが良いが、80 ms ではほとんど欠けず、埋めるとかえって
10〜50 ms のずれが生じた。そのため既定では埋めず（audio.fill_gaps: false）、時刻の飛びを数えるだけにする。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass
class GapStats:
    chunks: int = 0  # 受け取ったバッファの数
    received_s: float = 0.0  # 届いた音声の長さ
    gaps: int = 0  # 無音で埋めた回数
    gap_s: float = 0.0  # 埋めた長さの合計
    overlaps: int = 0  # 時刻が戻っていて、重なりを捨てた回数
    overlap_s: float = 0.0
    resyncs: int = 0  # 時刻が大きく飛んだので埋めずに合わせ直した回数
    no_pts: int = 0  # 時刻の付いていないバッファの数（そのまま後ろにつなげる）

    @property
    def loss_ratio(self) -> float:
        total = self.received_s + self.gap_s
        return self.gap_s / total if total > 0 else 0.0

    def as_dict(self) -> dict:
        return {**asdict(self), "loss_ratio": self.loss_ratio}

    def summary(self, filled: bool = True) -> str:
        if not filled:
            return (f"{self.received_s:.1f} s received; timestamps jumped ahead {self.gaps}x "
                    f"({self.gap_s * 1000:.0f} ms) and back {self.overlaps}x ({self.overlap_s * 1000:.0f} ms), "
                    f"audio left as is")
        return (f"{self.received_s:.1f} s received, {self.gaps} gaps filled ({self.gap_s * 1000:.0f} ms, "
                f"{100 * self.loss_ratio:.1f}% lost), {self.overlaps} overlaps trimmed "
                f"({self.overlap_s * 1000:.0f} ms), {self.resyncs} resyncs, {self.no_pts} without timestamps")


class GapFiller:
    """Insert silence where the buffer timestamps jump ahead; drop audio that overlaps what was already passed on.

    `push(data, pts_s)` returns the samples to append. The output keeps a running sample count anchored to the
    first timestamp, so it never drifts from the timestamps by more than `tolerance_s`.
    """

    def __init__(self, sample_rate: int, tolerance_s: float = 0.008, max_fill_s: float = 2.0, fill: bool = True,
                 trace: bool = False) -> None:
        self.sample_rate = sample_rate
        self.tolerance_s = tolerance_s
        self.max_fill_s = max_fill_s
        self.fill = fill  # False: 抜けや重なりを数えるだけで、音声は変えない（比較用）
        self.stats = GapStats()
        self.trace: list[tuple[float, float, int]] | None = [] if trace else None  # (PTS, 予想とのずれ, サンプル数)
        self._origin: float | None = None  # 時刻の基準（最初のバッファか、合わせ直したバッファの PTS）
        self._count = 0  # 基準から出力したサンプル数

    def summary(self) -> str:
        return self.stats.summary(self.fill)

    def _expected(self) -> float:
        assert self._origin is not None
        return self._origin + self._count / self.sample_rate

    def push(self, data: np.ndarray, pts_s: float | None) -> np.ndarray:
        data = np.asarray(data)
        n = len(data)
        sr = self.sample_rate
        self.stats.chunks += 1
        self.stats.received_s += n / sr
        if pts_s is None:
            self.stats.no_pts += 1
            out = data
        elif self._origin is None:
            self._origin, self._count = pts_s, 0
            out = data
        else:
            d = pts_s - self._expected()
            if self.trace is not None:
                self.trace.append((pts_s, d, n))
            if not self.fill:
                if abs(d) > self.tolerance_s:
                    self.stats.gaps += d > 0
                    self.stats.gap_s += max(d, 0.0)
                    self.stats.overlaps += d < 0
                    self.stats.overlap_s += max(-d, 0.0)
                    self._origin, self._count = pts_s, 0  # 数えたら、その時刻に合わせ直す
                out = data
            elif abs(d) > self.max_fill_s:  # 切断・再接続など。無音で埋めると長すぎるので合わせ直す
                self.stats.resyncs += 1
                self._origin, self._count = pts_s, 0
                out = data
            elif d > self.tolerance_s:
                k = int(round(d * sr))
                self.stats.gaps += 1
                self.stats.gap_s += k / sr
                out = np.concatenate([np.zeros((k,) + data.shape[1:], dtype=data.dtype), data])
            elif d < -self.tolerance_s:
                k = min(n, int(round(-d * sr)))
                self.stats.overlaps += 1
                self.stats.overlap_s += k / sr
                out = data[k:]
            else:
                out = data
        if self._origin is not None:
            self._count += len(out)
        return out

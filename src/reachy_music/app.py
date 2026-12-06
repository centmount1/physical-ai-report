"""Command-line entry point: wire audio -> AI beat tracking -> phase tracker -> choreography -> robot.

スレッド構成:
  - 音源（コールバックまたはスレッド）がリングバッファに書く
  - トラッカースレッドが hop_s ごとに窓推論し、最新の BeatEstimate を共有する
  - メインスレッドが 50Hz の制御ループを回す（PLL → 先回り → 振付 → 安全クランプ → 送信 → 記録）
"""

from __future__ import annotations

import argparse
import copy
import logging
import threading
import time
from pathlib import Path

import numpy as np
import yaml

from reachy_music.audio_sources import AudioSource, FileSource, make_audio_source
from reachy_music.beat_backends import make_backend
from reachy_music.beat_tracker import BeatTracker, Metronome
from reachy_music.choreography import Choreographer, SafetyLimiter
from reachy_music.config import Config, load_config, set_dotted
from reachy_music.local_cache import project_root
from reachy_music.pll import PhaseTracker, lookahead
from reachy_music.recorder import Recorder
from reachy_music.ring_buffer import RingBuffer
from reachy_music.robot_bridge import make_bridge
from reachy_music.types import NEUTRAL, BeatEstimate

log = logging.getLogger("reachy_music")


class LatestEstimate:
    """Single-slot mailbox between the tracker thread and the control loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._seq = 0
        self._est: BeatEstimate | None = None

    def put(self, est: BeatEstimate) -> None:
        with self._lock:
            self._seq += 1
            self._est = est

    def get(self) -> tuple[int, BeatEstimate | None]:
        with self._lock:
            return self._seq, self._est


def _tracker_loop(cfg: Config, tracker: BeatTracker | None, ring: RingBuffer, mailbox: LatestEstimate,
                  recorder: Recorder | None, stop: threading.Event) -> None:
    metro = Metronome(cfg.tracker.metronome, t0=time.monotonic()) if tracker is None else None
    hop = cfg.tracker.hop_s
    while not stop.is_set():
        t_loop = time.monotonic()
        try:
            if metro is not None:
                est = metro.estimate(t_loop)
            else:
                audio, t_end = ring.latest(cfg.tracker.window_s)
                est = None
                if t_end is not None:
                    est = tracker.process(audio, t_end, time.monotonic(), cfg.audio.silence_rms)
            if est is not None:
                mailbox.put(est)
                if recorder is not None:
                    recorder.estimate(est)
        except Exception:
            log.exception("beat tracking failed")
        stop.wait(max(0.0, hop - (time.monotonic() - t_loop)))


def run(cfg: Config, duration: float | None = None, play: str | None = None, save_audio: bool = False) -> int:
    use_metronome = cfg.tracker.backend == "metronome"
    use_audio = not use_metronome or bool(cfg.audio.file.path and cfg.audio.source == "file")
    if cfg.audio.source == "reachy" and cfg.robot.mode == "dry":
        raise SystemExit("--audio reachy needs --robot sim or real")
    if play and cfg.audio.source == "file":
        raise SystemExit("--play is for listening with a microphone (--audio host_mic / reachy); use --wav for files")

    # 1) AI モデルを先に読み込む（読み込み中に曲が始まらないように）
    tracker = None
    if not use_metronome:
        backend = make_backend(cfg.tracker)
        backend.warmup(cfg.audio.sample_rate)
        tracker = BeatTracker(backend, cfg.tracker, cfg.audio.sample_rate)

    bridge = make_bridge(cfg.robot, use_media=use_audio and cfg.audio.source == "reachy")
    ring = RingBuffer(cfg.audio.ring_seconds, cfg.audio.sample_rate)
    mailbox = LatestEstimate()
    stop = threading.Event()
    recorder = Recorder(cfg) if cfg.log.enabled else None
    source: AudioSource | None = None
    player: FileSource | None = None
    play_ring: RingBuffer | None = None
    tracker_thread: threading.Thread | None = None

    try:
        # 2) ロボットを起こして中立姿勢へ
        bridge.connect()
        bridge.start()

        # 3) 音源とトラッカーを開始
        if use_audio:
            source = make_audio_source(cfg.audio, bridge)
            if save_audio and cfg.audio.source != "file":
                source.tap = []
            source.start(ring)
        tracker_thread = threading.Thread(
            target=_tracker_loop, args=(cfg, tracker, ring, mailbox, recorder, stop), daemon=True, name="tracker"
        )
        tracker_thread.start()

        # 音楽を Mac で鳴らし、マイクで聴く（--play）。解析はしない（聴くのはマイク）
        if play:
            pcfg = copy.deepcopy(cfg.audio)
            pcfg.file.path, pcfg.file.play = play, True
            player = FileSource(pcfg)
            play_ring = RingBuffer(1.0, cfg.audio.sample_rate)
            player.start(play_ring)

        # 4) 50Hz 制御ループ
        _control_loop(cfg, bridge, player or source, mailbox, recorder, duration)
    except KeyboardInterrupt:
        log.info("interrupted")
    finally:
        stop.set()
        song_offset = None  # ログの t − 曲の中の時刻
        if player is not None:
            player.stop()
        # 曲を Mac で鳴らした回は、曲の先頭がスピーカーから鳴った時刻（ログの t）を残す。
        # 正解の拍と比べるときや、動画に解析画面を重ねるとき（tools/make_video.py）に使う
        played, played_ring = player, play_ring
        if played is None and isinstance(source, FileSource) and source.play:
            played, played_ring = source, ring
        if played is not None and recorder is not None:
            _, t_end = played_ring.latest(0.0)
            if t_end is not None:
                t_music = t_end - played._pos / played.file_rate
                song_offset = recorder.relative(t_music) - cfg.audio.file.start_s
                recorder.write_json("playback.json", {
                    "file": Path(play or cfg.audio.file.path).name, "file_start_s": cfg.audio.file.start_s,
                    "t_start_s": recorder.relative(t_music)})
        if source is not None:
            try:
                source.stop()
            except Exception:
                log.exception("failed to stop the audio source")
            gaps = getattr(source, "gaps", None)
            if recorder is not None and gaps is not None:
                recorder.write_json("audio_stats.json", gaps.stats.as_dict())
            if recorder is not None and source.tap and source.tap_t_end is not None:
                # マイクの音（tools/eval_offline.py で、曲の正解の拍と比べられる）
                t_end = recorder.relative(source.tap_t_end)
                extra = {"song_t_end": t_end - song_offset} if song_offset is not None else {}
                np.savez_compressed(recorder.dir / "mic.npz", mic=np.concatenate(source.tap), t_end=t_end,
                                    sr=cfg.audio.sample_rate, **extra)
        if tracker_thread is not None:
            tracker_thread.join(timeout=2.0)
        bridge.stop()
        bridge.close()
        if recorder is not None:
            recorder.close()
            log.info("logs written to %s", recorder.dir)
    return 0


def _control_loop(cfg: Config, bridge, source: AudioSource | None, mailbox: LatestEstimate,
                  recorder: Recorder | None, duration: float | None) -> None:
    pll = PhaseTracker(cfg.sync)
    choreo = Choreographer(cfg.choreo)
    announced = 0
    limiter = SafetyLimiter(cfg.safety)
    limiter.reset(NEUTRAL)
    dt = 1.0 / cfg.sync.rate_hz
    t_start = time.monotonic()
    if recorder is not None:
        recorder.set_origin(t_start)
    next_tick = t_start
    last_seq = 0
    errors = 0
    next_meas = t_start
    next_status = t_start
    finished_at: float | None = None

    while True:
        now = time.monotonic()
        seq, est = mailbox.get()
        if seq != last_seq and est is not None:
            pll.update(est, now)
            last_seq = seq
        state = pll.step(now)
        target = choreo.step(lookahead(state, cfg.sync.lead_s), now - t_start)
        target = limiter.apply(target, dt)
        if choreo.changes != announced:
            announced = choreo.changes
            log.info("dance style %d: %s（%s）", announced, choreo.style, choreo.style.describe())

        try:
            bridge.send(target)
            errors = 0
        except Exception:
            errors += 1
            log.exception("send failed (%d in a row)", errors)
            if errors >= cfg.robot.max_consecutive_errors:
                log.error("too many consecutive errors, stopping")
                return

        if recorder is not None:
            meas = None
            if now >= next_meas:
                next_meas += 1.0 / cfg.log.state_rate_hz
                try:
                    meas = bridge.read_head_pose()
                except Exception:
                    log.debug("head pose read failed", exc_info=True)
            recorder.motion(now, state, target, pll.last_phase_error, meas, str(choreo.style))

        if now >= next_status:
            next_status += cfg.log.status_interval_s
            bar = f"{state.bar_pos}/{state.beats_per_bar}" if state.beats_per_bar else "-/-"
            log.info("t=%5.1fs  BPM %5.1f  conf %.2f  bar %s  beat %d", now - t_start, state.bpm,
                     state.confidence, bar, state.beat_index)

        if duration is not None and now - t_start >= duration:
            return
        if source is not None and source.finished.is_set():
            finished_at = finished_at or now
            if now - finished_at > 1.0:
                log.info("audio finished")
                return

        next_tick += dt
        delay = next_tick - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        elif delay < -5 * dt:
            next_tick = time.monotonic()  # 大きく遅れたら追いかけずに時刻を合わせ直す


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="reachy-music", description="Reachy Mini dances to music using AI beat tracking.")
    p.add_argument("--config", action="append", type=Path, default=[], help="extra YAML config file")
    p.add_argument("--audio", choices=["file", "host_mic", "reachy"], help="audio source")
    p.add_argument("--wav", help="audio file for --audio file (wav/flac/mp3...)")
    p.add_argument("--no-play", action="store_true", help="analyse the file without playing it on the Mac")
    p.add_argument("--save-audio", action="store_true", help="save what the microphone heard (mic.npz in the log)")
    p.add_argument("--play", metavar="WAV",
                   help="play this file on the Mac while listening with --audio host_mic or reachy (tests, videos)")
    p.add_argument("--start", type=float, help="start position in the file [s]")
    p.add_argument("--backend", choices=["beat_this", "metronome"], help="beat tracker")
    p.add_argument("--bpm", type=float, help="tempo for --backend metronome")
    p.add_argument("--robot", choices=["dry", "sim", "real"], help="dry-run, MuJoCo simulation or the real robot")
    p.add_argument("--host", help="robot hostname or IP (real robot only)")
    p.add_argument("--lead", type=float, help="motion lead time [s]")
    p.add_argument("--duration", type=float, help="stop after this many seconds")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="override e.g. choreo.sway_yaw_deg=20")
    p.add_argument("--no-log", action="store_true", help="do not write CSV logs")
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def config_from_args(args: argparse.Namespace) -> Config:
    root = project_root()
    cfg = load_config([root / "config" / "default.yaml", root / "config" / "local.yaml", *args.config])
    if args.audio:
        cfg.audio.source = args.audio
    if args.wav:
        cfg.audio.file.path = args.wav
        if not args.audio:
            cfg.audio.source = "file"
    if args.no_play:
        cfg.audio.file.play = False
    if args.start is not None:
        cfg.audio.file.start_s = args.start
    if args.backend:
        cfg.tracker.backend = args.backend
    if args.bpm is not None:
        cfg.tracker.metronome.bpm = args.bpm
    if args.robot:
        cfg.robot.mode = args.robot
    if args.host:
        cfg.robot.host = args.host
    if args.lead is not None:
        cfg.sync.lead_s = args.lead
    if args.no_log:
        cfg.log.enabled = False
    for item in args.set:
        key, _, value = item.partition("=")
        set_dotted(cfg, key.strip(), yaml.safe_load(value))
    return cfg


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    cfg = config_from_args(args)
    if cfg.audio.source == "file" and not cfg.audio.file.path and cfg.tracker.backend != "metronome":
        raise SystemExit("give an audio file with --wav, or use --audio host_mic / reachy, or --backend metronome")
    return run(cfg, args.duration, args.play, args.save_audio)

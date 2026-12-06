# 設計書 — Reachy Mini「音楽を聴いて踊るロボット」

Physical AI 応用2講座 最終課題 / プロジェクト名: **reachy_music**

- 版: **v0.3**（応用2向け縮小版。合格優先・Mac 1台・ROS 2 なし）
- 改訂日: 2026-12-06（v0.2 は `docs/archive/DESIGN_v0.2_ros2.md`）
- 実装担当: Claude Code（本ドキュメントを唯一の仕様とする）
- 対象ロボット: Reachy Mini **Wireless**（実機はユーザー保有。Mac から Wi-Fi で接続）
- 提出締切: **2027-01-07（木）17:00**（提出開始 2026-12-10）。目標提出日 2027-01-06

---

## 0. v0.2 からの変更点

| # | 変更 | 理由 |
|---|---|---|
| 1 | **ROS 2 を外し、1つの Python プロセス（スレッド3本）で構成する** | ROS 2 は課題の必須条件ではない（「他のツールの使用も可」）。macOS では非公式で導入リスクが大きい |
| 2 | **AI による拍推定を最小構成（MVP）に入れる** | v0.2 の合格ライン（M3）は librosa（動的計画法、非 AI）で、「AI 必須」を満たさない恐れがあった |
| 3 | **AI バックエンドを BeatNet → beat_this に変更** | BeatNet は madmom のビルド失敗が多く、リアルタイム API が自前のマイク入力に縛られる。beat_this は PyTorch のみで、任意の音声配列を渡せ、ダウンビートも出る |
| 4 | **音源を3系統（ロボットのマイク / Mac のマイク / WAV ファイル）から切り替えられるようにする** | ロボットのマイクが動かない場合（WebRTC、全ゼロ不具合）でもデモを止めない |
| 5 | 開発・実行環境を **Mac 1台（uv、依存とキャッシュはプロジェクト内）** にする | 機材の制約と、Mac 本体の環境を汚さないため |
| 6 | 縮小: XMOS 自動リブート、サビ検出、3拍子/4拍子の振付切り替え、udev ルールなどを削る | 合格を最優先し、締切までの工数を確保する |

---

## 1. プロジェクト概要

### 1.1 目的

Reachy Mini が**音楽を聴き**、AI で**拍・ダウンビート（小節の1拍目）・テンポ**を推定する。推定に**位相同期（PLL）**で追従し、**頭（6自由度）・体の回転・アンテナ2本**で音楽に合わせて踊る。

### 1.2 必須要件（講義側）との対応

| 要件 | 本書での対応 |
|---|---|
| 何らかの形で AI を使用（推論のみで可） | 拍・ダウンビート推定に **beat_this**（Transformer ベースのニューラルネット、ISMIR 2024）の推論を使う。§6.2 |
| ロボットがタスクを実行する様子の動画（1〜3分） | 実機（Reachy Mini Wireless）が音楽に合わせて踊る様子を撮影する。§10 |
| コード一式 / レポート | GitHub（public）/ PDF。§10 |

### 1.3 対象外（やらないこと）

- ROS 2 ノードグラフ（余力があれば M3 で薄いラッパーを足す。必須にはしない）
- 楽曲の自動生成、音声対話、腕・脚の制御（Reachy Mini には無い）
- 接触を伴うタスク（応用2の優秀生向け要素だが、目標が合格なので扱わない）

---

## 2. 用語

| 用語 | 意味 |
|---|---|
| 拍（beat） | 音楽の基本パルス |
| ダウンビート（downbeat） | 小節の1拍目 |
| 拍子（beats_per_bar） | 1小節あたりの拍数（4/4 なら 4） |
| BPM | 1分あたりの拍数 |
| 位相（phase） | 拍の中での位置。0 = 拍の瞬間、0.5 = 拍と拍の中間 |
| 先回り時間（lead） | ロボットが指令を受けてから実際に動くまでの遅れを見越して、少し先の位相で動作を作る時間 |
| dry-run | 実機やシミュレーターに接続せず、指令値をログに出すだけのモード |

---

## 3. システム構成

### 3.1 実行環境

- **Mac（Apple M3）上の 1 つの Python プロセス**ですべて動かす。
- ロボットへは SDK で接続する。
  - 実機: `ReachyMini(host=<ホスト名 or IP>, connection_mode="network")`（Wi-Fi）
  - シミュレーター: `mjpython -m reachy_mini.daemon.app.main --sim` を起動し、localhost に接続する
- 依存は uv で管理する。`.venv` と uv キャッシュ、torch・Hugging Face のキャッシュは、すべてプロジェクトフォルダの中に置く（§7.1）。

### 3.2 データの流れ

```
[AudioSource スレッド]                [BeatTracker スレッド]                    [Motion ループ 50Hz（メインスレッド）]
 reachy | host_mic | file  ──>  RingBuffer(12s) ──> beat_this 窓推論 (~2Hz) ──> BeatEstimate ──> PhaseTracker(PLL)
   (16kHz mono float32)          (時刻付き)          拍・ダウンビート → テンポ・位相      (共有, lock)      │
                                                                                                         v
                                                                                       Choreography（レイヤ合成）
                                                                                                         │
                                                                                       SafetyLimiter（角度・速度クランプ）
                                                                                                         │
                                                                         Recorder(CSV) <──┤
                                                                                                         v
                                                                                       RobotBridge ──SDK──> Reachy Mini / sim / dry-run
Metronome（開発用: 固定 BPM の BeatEstimate を出す。beat_this の代わりに差し込める）
```

### 3.3 設計原則

1. **SDK（`reachy_mini`）を import するのは `robot_bridge.py` だけ。** ロボットのマイクも RobotBridge 経由で取得する。これにより dry-run と単体テストができる。
2. **中核ロジック（`pll.py`、`choreography.py`、`beat_tracker.py` の推定部）は純粋な Python / numpy で書く。** スレッドや I/O から切り離し、pytest で決定的にテストする。
3. **音源と AI バックエンドは交換可能にする。** 共通インタフェース（`AudioSource`、`BeatBackend`）の下に置く。
4. **安全側に倒す。** 角度・速度のクランプ、起動時と終了時の姿勢遷移、通信エラーが続いたら停止する。
5. **数値はすべて設定ファイル（`config/default.yaml`）に出す。** コード内に定数を直書きしない。

---

## 4. リポジトリ構成

```
physical-ai-report/
├── README.md                    # 概要・セットアップ・実行手順（第三者が 30 分で再現できること）
├── pyproject.toml / uv.lock     # 依存の固定（uv）
├── config/
│   ├── default.yaml             # 全パラメータ（既定値）
│   ├── real.yaml                # 実機用の上書き（lead_s など）
│   ├── host_mic.yaml            # Mac のマイクで聴く（入力の遅れ）
│   └── reachy_mic.yaml          # ロボットのマイクで聴く（入力の遅れ）
├── docs/
│   ├── DESIGN.md                # 本書
│   ├── REPORT.md                # レポート原稿（提出時に PDF 化）
│   └── archive/DESIGN_v0.2_ros2.md
├── src/reachy_music/
│   ├── __main__.py / app.py     # CLI とスレッドの組み立て
│   ├── config.py                # YAML 読み込み・型付き設定
│   ├── local_cache.py           # torch / HF などのキャッシュをプロジェクト内に向ける
│   ├── types.py                 # BeatEstimate, MotionTarget などのデータ型
│   ├── audio_sources.py         # FileSource / HostMicSource / ReachyMicSource
│   ├── ring_buffer.py           # 時刻付きリングバッファ
│   ├── beat_backends/
│   │   ├── base.py              # BeatBackend 抽象
│   │   ├── beat_this_backend.py # 本命（AI）
│   │   └── librosa_backend.py   # 比較用ベースライン（任意）
│   ├── beat_tracker.py          # 窓推論 → BeatEstimate（テンポ・位相・小節位置・信頼度）、開発用の Metronome
│   ├── synth.py                 # 合成曲（テスト用の make_track、デモ・評価用の render_song。拍の正解つき）
│   ├── pll.py                   # PhaseTracker（位相同期）
│   ├── choreography.py          # 動作生成（レイヤ合成）、曲ごとの技の選び直し（Choreographer）、SafetyLimiter
│   ├── moves.py                 # 首・アンテナ・体の「技」（拍の位相 → 角度の純粋関数）
│   ├── robot_bridge.py          # DryRunBridge / ReachyBridge（SDK の唯一の出口）
│   └── recorder.py              # CSV ログ
├── scripts/sim.sh               # シミュレーターをプロジェクト内に閉じ込めて起動
├── tests/                       # pytest
└── tools/
    ├── make_click_wav.py        # 合成曲・クリック音（BPM・拍子指定）
    ├── make_songs.py            # デモ・評価用の5曲（一定テンポ3曲、テンポが変わる2曲）と拍の正解 CSV
    ├── eval_offline.py          # 曲ファイルで拍推定を時間順に走らせ、正解と比べる（ロボット不要）
    ├── robot_check.py           # 実機の動作確認、各軸の向き、指令→実測の遅れの計測
    ├── mic_check.py             # マイクの音量・AI の BPM・入力の遅れ（再生音との相互相関）
    └── plot_logs.py             # CSV → レポート用グラフ
```

---

## 5. データ型とパラメータ

### 5.1 データ型（`types.py`、dataclass）

```python
@dataclass(frozen=True)
class BeatEstimate:
    t_wall: float          # 推定を出した時刻 (time.monotonic)
    period_s: float        # 拍の周期 [s]（= 60 / BPM）
    t_beat_ref: float      # 直近の信頼できる拍の時刻 (monotonic)
    bar_pos_ref: int       # その拍の小節内位置 1..beats_per_bar（0 = 不明）
    beats_per_bar: int     # 0 = 不明, 3, 4, ...
    confidence: float      # 0..1
    energy: float          # 0..1（直近の音量。エネルギー層用、任意）

@dataclass(frozen=True)
class SyncState:           # PhaseTracker の出力（50Hz）
    phase: float           # 0..1（拍内位相）
    beat_index: int        # 起動からの累積拍数
    bar_pos: int           # 1..beats_per_bar（0 = 不明）
    beats_per_bar: int
    period_s: float
    confidence: float
    since_beat_s: float    # 直前の拍からの経過時間（アクセントの減衰用）
    is_downbeat: bool      # 直前の拍がダウンビートか

@dataclass(frozen=True)
class MotionTarget:
    x_mm: float; y_mm: float; z_mm: float
    roll_deg: float; pitch_deg: float; yaw_deg: float
    antenna_right_rad: float; antenna_left_rad: float
    body_yaw_rad: float
```

### 5.2 パラメータ（`config/default.yaml` の骨子）

```yaml
audio:
  source: file              # file | host_mic | reachy
  sample_rate: 16000
  chunk_s: 0.05
  ring_seconds: 12.0
  input_latency_s: 0.0      # 入力経路の遅延（実測して調整）
  file: { path: "", play: true, start_s: 0.0 }
  host_mic: { device: null }
tracker:
  backend: beat_this        # beat_this | librosa | metronome
  window_s: 10.0
  hop_s: 0.5
  edge_margin_s: 0.4        # 窓の末尾付近の拍は信頼度が低いので位相基準に使わない
  min_bpm: 60
  max_bpm: 180
  device: auto              # auto | cpu | mps
  checkpoint: final0
  metronome: { bpm: 120, beats_per_bar: 4 }
sync:
  rate_hz: 50
  kp_phase: 0.3
  alpha_period: 0.3
  max_phase_step: 0.08
  lead_s: 0.15              # 既定（シミュレーター向け）。実機は config/real.yaml で 0.16
  min_confidence: 0.3
  hold_s: 3.0               # 推定が途絶えても自由走行を続ける時間
choreo: { ... 振幅・減衰・符号 ... }
safety: { ... 各軸の上限と速度上限 ... }
robot: { mode: dry, host: reachy-mini.local, wake_on_start: true, sleep_on_exit: true }
log: { dir: logs, state_rate_hz: 10 }
```

---

## 6. アルゴリズム

### 6.1 音声入力

- 内部形式は **16kHz・モノラル・float32**。ステレオはチャンネル平均でモノラルにする。
- `RingBuffer` は「最後のサンプルの取得時刻（monotonic − `input_latency_s`）」を保持する。これで窓内の各サンプルの絶対時刻を復元できる。
- 音源:
  - `file`: WAV や MP3 などを読み込み、16kHz に変換（soxr）。**実時間のペースで**チャンクをリングバッファに流す。`play: true` のときは同じ音を Mac のスピーカーで再生する（解析と音が同期する）。
  - `host_mic`: sounddevice（PortAudio）で Mac のマイクから取る。
  - `reachy`: RobotBridge 経由で `media.start_recording()` / `media.get_audio_sample()`（WebRTC, float32 (n,2) 16kHz）。
- 入力の健全性: RMS が `1e-6` 未満の状態が続いたら（全ゼロ不具合）警告を出し、`confidence` を 0 にする。動作は待機姿勢に縮退する。

### 6.2 AI による拍・ダウンビート推定（beat_this）

- `hop_s`（0.5 秒）ごとに、リングバッファから直近 `window_s`（10 秒）を取り出して beat_this で推論する。出力は窓内の拍時刻とダウンビート時刻の列。
- 推論の前に、窓の音量を `target_rms` にそろえる（増幅は `max_gain_db` まで）。Mac の内蔵マイクは音が小さく（rms 0.0016）、そのままでは余計な拍が混じって信頼度が 0 になったため。雑音を増幅した場合は信頼度が下がり、位相補正に使われない。
- 窓の時刻を絶対時刻に直し、次を求める。
  - **周期**: 拍の時刻を拍番号に対して当てはめて求める（`tempo_fit`）。既定の `quadratic` は2次式で当てはめ、窓の終わり（位相基準の拍）での瞬間テンポを使う。`linear` は窓の平均テンポになり、だんだん速くなる曲で約 5 BPM 遅れた（合成曲での評価: ±5 BPM 以内が 65% → 99%）。`[min_bpm, max_bpm]` に入るよう倍・半分で補正する。
  - **位相基準**: 窓の末尾から `edge_margin_s` より前にある最後の拍を `t_beat_ref` とする。
  - **小節位置**: `t_beat_ref` の直前のダウンビートから数えた拍数で決める。`beats_per_bar` はダウンビート間の拍数の中央値。
  - **信頼度**: 拍間隔のばらつき（変動係数）と、窓内の拍数から 0..1 で算出する。ほぼ無音（`min_rms` 未満）のときは推定しない。
- バックエンドは `BeatBackend.infer(audio, sr) -> (beats_s, downbeats_s)` に統一する。librosa（拍のみ）と metronome（固定 BPM）も同じ形で差し替えられる。

### 6.3 位相同期（PhaseTracker / PLL）

推定は 0.5 秒ごとにしか届かず、遅れもある。そこで、制御側で**連続した位相**を自分で進め、推定が届くたびに補正する。

```
毎周期 (dt = 1/50 s):
    phase ← phase + dt / period
    phase が 1 を超えたら: phase -= 1, beat_index += 1, bar_pos を 1 つ進める（beats_per_bar で一周）

BeatEstimate 受信時（confidence ≥ min_confidence のとき）:
    φ_meas ← ((now − t_beat_ref) / period_meas) mod 1          # 推定が示す「今の位相」
    err    ← wrap(φ_meas − phase) ∈ [−0.5, 0.5)
    phase  ← phase + clamp(kp_phase · err, ±max_phase_step)     # 位相の引き込み
    period ← period + alpha_period · (period_meas − period)    # 周期の平滑化
    bar_pos は推定の小節位置と矛盾したら、推定側に合わせ直す
```

- 推定が `hold_s` 以上途絶えたら、confidence を徐々に下げる（自由走行 → 待機）。
- **先回り（lead）**: 振付は `phase(now + lead_s)` で評価する。指令からロボットが実際に動くまでの遅れ（Wi-Fi 経由で 50〜150ms 程度を想定）を打ち消すためで、実測して調整する。

### 6.4 動作生成（Choreography、工夫ポイント）

純粋関数 `choreograph(sync, t, cfg, style) -> MotionTarget` で、次のレイヤを合成する。

| レイヤ | 入力 | 動き |
|---|---|---|
| **① 周期（技）** | `phase`, `beat_index`, `bar_pos` | 首・アンテナ・体の「技」（`moves.py`）を1つずつ組み合わせる（下表）。既定は 2拍で1往復する左右スウェイ＋拍ごとのうなずき＋小節で1往復する体の回転 |
| **② アクセント** | `since_beat_s`, `is_downbeat` | 拍ごとに減衰インパルス（`exp(−t/τ)`）でアンテナを跳ね上げ、うなずきを強める。**ダウンビートでは振幅を `downbeat_gain` 倍（既定 2）にする** |
| ③ エネルギー（任意） | `energy` | 全体の振幅を音量でスケールする |

- 全体の振幅に `smoothstep(confidence)` を掛ける。音楽が無い・信頼度が低いときは、小さな「呼吸」の動きだけにする。

**技の組み合わせ（曲ごとにランダム）**: `Choreographer` が、曲が変わるたびに各部位の技を選び直す（`choreo.style_mode: random`）。首6 × アンテナ6 × 体4 = 144 通り。

| 部位 | 技 |
|---|---|
| 首 | sway（2拍で左右に振る）/ nod（拍ごとに大きくうなずく）/ tilt（左右にかしげる）/ circle（1小節で頭を回す）/ bounce（8分音符で小刻みに上下、115 BPM まで）/ look（1小節かけて見渡す） |
| アンテナ | mirror（左右対称にパタパタ）/ lean（2本そろって傾ける）/ flap（8分音符で羽ばたく、125 BPM まで）/ wave（左右をずらして波）/ ping（止めて拍で跳ねる）/ tick（右・左と交互に跳ねる） |
| 体 | bar（1小節で回す）/ half（2小節で大きく回す）/ twist（2拍で小さくひねる）/ still（止める） |

- 曲の変わり目の判定: 直近 1 秒のテンポが落ち着いていて（ばらつき 2.5% 以内）、前に技を選んだときから 12% 以上変わったとき、または拍子の系統（2・4拍子系 ↔ 3拍子）が 3 秒続けて変わったとき。2拍子と4拍子は beat_this が取り違えやすいので同じ系統とみなす。テンポが動いている途中では切り替えない。実機では曲の切れ目で拍子の推定が約 1 秒だけ 3拍子に揺れて余計に切り替わったため、拍子は長めに見る。
- 切り替えは次の小節の頭で、1拍かけて前の技から混ぜる（動きが飛ばない）。速い曲では細かすぎる技（bounce、flap）を選ばない。前の技と同じ技は選ばない。
- どの組み合わせでも安全上限の内側に収まることをテストで確かめる（上限に最も近いのはアンテナの 66° / 70°）。`choreo.seed` を決めると毎回同じ組み合わせになる（動画の撮り直し用）。
- `SafetyLimiter`（状態あり）が、各軸の上限と 1 周期あたりの変化量（速度上限）でクランプする。

### 6.5 制御ループと安全

- 50Hz で `robot_bridge.send(target)` を呼ぶ（SDK の `set_target`）。送るのは常に最新値だけ。
- 起動時: `wake_up()` → `goto_target(中立姿勢, duration=1.0)`。終了時（Ctrl-C を含む）: 中立姿勢へ `goto_target` → `goto_sleep()`。
- SDK の例外が 3 回続いたら、ループを止めて終了処理に入る。

---

## 7. 開発環境

### 7.1 Mac を汚さない構成

- Python は uv で導入済みの 3.12 を使う（`python-downloads = "never"`）。
- `.venv` と uv キャッシュ（`[tool.uv] cache-dir = ".uv-cache"`）はプロジェクト内に置く。
- torch のモデル重み（`TORCH_HOME`）、Hugging Face（`HF_HOME`）、matplotlib の設定は、`local_cache.py` が起動時にプロジェクト内の `.cache/` へ向ける。
- シミュレーターは `scripts/sim.sh` で起動する。デーモンの `HOME` をプロジェクト内の `.cache/home` に向けて、設定ファイルを Mac のホーム（`~/Library/Application Support/reachy_mini`）に書かせない。SDK デーモンの匿名テレメトリも `DO_NOT_TRACK=1` / `REACHY_MINI_TELEMETRY=0` で止める。
- brew などでシステムにインストールはしない。片付けはプロジェクトフォルダを消すだけでよい。
- Docker は、テストの再現（Linux）と採点者向けの手順確認に使う（任意）。

### 7.2 SDK の要点（v1.15 系。公式ドキュメントで確認）

- 接続: `ReachyMini(host=..., connection_mode="network" | "localhost_only" | "auto")`
- 動作: `set_target(head=4x4, antennas=[r, l], body_yaw=rad)`（補間なし、高頻度用）、`goto_target(..., duration, method="minjerk")`、`wake_up()`、`goto_sleep()`
- 状態: `get_current_head_pose()`（4x4）、`get_current_joint_positions()`
- 音声: `media.start_recording()`、`media.get_audio_sample()`、`media.get_input_audio_samplerate()`、`media.get_DoA()`（0 = 左、π/2 = 正面、π = 右）
- 注意: ロボットでアプリを実行している間は Python スクリプトを動かせない。
- 実機で確認したこと（2026-12-06、Wireless 機）:
  - ロボット側のデーモンと Mac 側の SDK のバージョンをそろえる（SDK は不一致を警告する）。届いた時点のデーモンは 1.9.0 だったので、公式の更新（`POST /update/start`）で 1.15.1 にした。
  - 実機は起動直後にモーターが無効（脱力）。`wake_up()` だけでは動かないので、`enable_motors()` → `wake_up()` の順に呼ぶ。終了時は `goto_sleep()` のあと `disable_motors()` で元の状態に戻す（`robot.disable_motors_on_exit`）。
  - モーターは P 制御のみ（`hardware_config.yaml` の pid = 300, 0, 0）で柔らかい。速い動きは目標に届かず、振幅は指令の 0.55〜0.8 倍、遅れは pitch / z で約 160ms、yaw で約 190ms（`tools/robot_check.py` とダンス中のログで計測）。

---

## 8. マイルストーン

| # | 期間 | 内容 | 完了条件（DoD） |
|---|---|---|---|
| **M0** | 12/7–12/8 | 環境構築と初期の調査 | `uv sync` が通る。beat_this が合成クリック／WAV で拍とダウンビートを出せる。シミュレーターが起動する。Mac から実機で wake_up → goto → sleep ができる。音声経路が確定する（ロボットのマイクで peak > 0.01、だめなら Mac のマイク） |
| **M1** | 12/9–12/12 | 動く土台 | robot_bridge（dry-run／sim／実機）、pll、choreography（①②）、metronome。シミュレーター→実機の順に 120BPM に合わせて揺れる。クランプのテストが通る |
| **M2 ★MVP** | 12/13–12/18 | AI で聴いて踊る（**合格ライン**） | audio_sources（3系統）と beat_tracker（beat_this）。テンポの違う2曲で実機が拍に同期する（BPM 誤差 ±5 以内）。ダウンビートで動きが大きくなる |
| 保険 | 12/19–12/20 | 提出できる状態にする | 1分程度の仮動画、README、GitHub へ push（提出時に public にする）、レポートの骨子 |
| M3 | 12/21–12/30 | 加点（任意）と年末の予備日 | エネルギー層、DoA、指令 vs 実測グラフ、librosa との比較、ROS 2 ラッパーから選ぶ |
| M4 | 1/2–1/5 | 収録・編集・レポート | 動画 1〜3分、レポート PDF、YouTube へアップロード |
| 提出 | 1/6 | omnicampus＋YouTube | 締切の1日前 |

---

## 9. テスト・検証

| 種別 | 方法 |
|---|---|
| 単体 | `pll`: 一定周期の推定を与えると位相誤差が収束する／位相の補正量がクランプされる／推定が途絶えると信頼度が下がる |
| 単体 | `choreography`: 出力が安全範囲内／同じ入力で同じ出力（決定的）／ダウンビートの振幅が通常拍より大きい／`SafetyLimiter` の速度上限 |
| 単体 | `beat_tracker`: 合成クリック（90/120/150 BPM、4/4）で BPM 誤差 ±5 以内、小節位置が合う（beat_this が入っていない環境ではスキップ） |
| 結合 | dry-run: `uv run python -m reachy_music --audio file --wav <曲> --robot dry` で、拍と指令値がログに出る |
| シミュレーター | MuJoCo 上のロボットが WAV の拍に合わせて動く |
| 実機 | 推定 BPM と実際の曲を聴き比べる。CSV からグラフを作る（BPM 推移、位相誤差、指令 vs 実測の頭姿勢） |

---

## 10. 提出物

| # | 提出物 | 形式 | 備考 |
|---|---|---|---|
| 1 | レポート | PDF | `説明資料_PAI最終課題_<omnicampusアカウント名>.pdf` |
| 2 | コード一式 | GitHub | **public** |
| 3 | 動画 | MP4 → YouTube | 1〜3分。倍速時は明記。タイトル `PAI最終課題_<アカウント名 or ID>`。限定公開以上。「子ども向け」「年齢制限」はいいえ。インスタントプレミアム公開はオフ。採点完了まで削除しない |

**動画の構成（約2分）**: タイトルと目的 → 構成図 → 実演①（遅い曲→速い曲でテンポに追従。推定 BPM を画面に重ねる）→ 実演②（ダウンビートの強調）→ グラフとまとめ。音楽はロイヤリティフリーに限る。

**レポートの章立て**: 概要・目的 / システム構成 / 使用技術（Reachy Mini SDK、beat_this） / 工夫点（AI によるダウンビート推定、窓推論＋PLL による遅延補償と拍同期、レイヤ合成による振付、音源の代替経路による頑健性、SDK を1か所に閉じ込めた差し替え可能な設計） / 結果（グラフ） / 考察・反省 / 参考資料。

**個人情報**: 氏名・所属・メール・ロボットの IP やシリアル番号を、コード・ログ・動画・PDF に入れない。IP は設定や引数で渡し、リポジトリにコミットしない。

---

## 11. Claude Code への実装指示

1. 本ドキュメントを仕様とする。逸脱が必要なら、先に理由を示して承認を得る。
2. マイルストーン単位で進め、完了時に実行コマンドと結果を報告する。
3. 実機を動かすコマンドは、ユーザーがロボットの前にいることを確認してから実行する。
4. GitHub リポジトリの作成と public 化は、実行の直前にユーザーに確認する。
5. コーディング規約: Python 3.12、型ヒント、`logging` を使う、数値は設定ファイルへ、例外は握りつぶさずログを出す（制御ループは落とさない）、`reachy_mini` の import は `robot_bridge.py` だけ。
6. 禁止: 個人情報の混入、既存の Reachy Mini コミュニティアプリのコードのコピー、権利処理が必要な音源の使用、安全限界を超える指令。

---

## 12. 未確定事項

| # | 事項 | 確認方法 |
|---|---|---|
| 1 | ~~ロボットのマイク音声が Mac から取れるか（WebRTC）~~ | **済（制約あり）**: 取れる（peak 1.0）。遅れ約 250ms（`config/reachy_mic.yaml`）。ただし映像と一緒に届くため約 1.6% のサンプルが欠け、BPM が高めに出る。踊っている間は信頼度が下がる → 本番は `file` か `host_mic`（遅れ 53ms、`config/host_mic.yaml`） |
| 2 | ~~beat_this の推論時間~~ | **済**: 10 秒窓で CPU 約 74ms、MPS 約 42ms |
| 3 | ~~指令から動作までの遅れ（`lead_s`）~~ | **済**: 実機 pitch / z で約 160ms → `config/real.yaml` で `lead_s: 0.16`。シミュレーターは約 130ms |
| 4 | ~~`create_head_pose` の引数と pitch の符号~~ | **済**: 実機で pitch + は下向き（`pitch_sign: 1` のまま）。アンテナは右 +・左 − で左右対称 |
| 5 | 使用楽曲 | 自作の合成曲（`tools/make_songs.py`）を候補にする。市販曲を使う場合はロイヤリティフリーのものに限る |

---

## 13. 参考資料

- Reachy Mini Python SDK — https://huggingface.co/docs/reachy_mini/main/SDK/python-sdk
- Reachy Mini SDK リポジトリ — https://github.com/pollen-robotics/reachy_mini
- Reachy Mini シミュレーション — https://huggingface.co/docs/reachy_mini/main/platforms/simulation/get_started
- beat_this（CPJKU） — https://github.com/CPJKU/beat_this
- Foscarin, Schlüter, Widmer, "Beat this! Accurate beat tracking without DBN postprocessing", ISMIR 2024
- マイク全ゼロ不具合 #770 — https://github.com/pollen-robotics/reachy_mini/issues/770

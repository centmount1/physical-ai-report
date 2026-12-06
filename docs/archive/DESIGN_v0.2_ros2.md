# 設計書 — Reachy Mini × ROS 2「音楽を聴いて反応するロボット」

Physical AI 応用1講座 最終課題 / プロジェクト名（仮）: **reachy_music_ros2**

- 版: v0.2（設計フェーズ）
- 作成日: 2026-10-12
- 実装担当: Claude Code（本ドキュメントを唯一の仕様とする）
- 対象ロボット: Reachy Mini（Wireless / Lite いずれか。実機はユーザー保有）
- 提出締切: 2026-11-02（月）AM10:00

---

## 1. プロジェクト概要

### 1.1 目的

Reachy Mini が**自分の4マイクアレイで実際の音を聴き**、テンポ・拍・周波数帯域ごとのエネルギー・音源方向を推定し、**頭（6自由度）・体の回転・アンテナ2本**を使って音楽に同期した動作を行う。これらを **ROS 2 のノードグラフ**として実装する。

### 1.2 なぜ ROS 2 なのか（差別化の核）

Reachy Mini は公式に **Python SDK / JavaScript SDK** を提供するが、**ROS 2 ノードは提供していない**（フルサイズの Reachy 2 には `reachy2_core` があるが、Mini には無い）。したがって「Reachy Mini を ROS 2 で制御するブリッジを自作する」こと自体が本課題の技術的独自性である。

> 講義のサンプル（ROS講座39、ROS2+Gazebo、SO-101 等）はいずれも「ROS 側が主、ロボットが従」の構成。本プロジェクトは**実機のセンサ（音）を ROS 2 に取り込み、推論して、実機を動かす**という閉ループを組む点で差別化される。

### 1.3 必須要件（講義側）

| 要件 | 本書での対応 |
|---|---|
| 何らかの形で AI を使用（推論のみでも可） | 拍・ダウンビート・拍子推定を**ニューラルネット推論**（BeatNet: CRNN + パーティクルフィルタ）で行う。§7.2 |
| ROS / シミュレータ、または他ツール・実機でも可 | ROS 2 + 実機（Reachy Mini）。公式 MuJoCo シミュレーションも補助的に使用 |
| 動画 1〜3分（倍速時は明記） | §12.2 |
| コード一式 / レポート | GitHub public / PDF。§12 |

### 1.4 対象外（やらないこと）

- 楽曲の自動生成（AI作曲）。本件は**聴覚入力 → 動作生成**に集中する
- 腕・脚の制御（Reachy Mini に存在しない）
- 音声対話（Conversation App 系）。必要になれば別ノードとして後付け

---

## 2. 用語

| 用語 | 意味 |
|---|---|
| 拍（beat） | 音楽の基本パルス |
| ダウンビート（downbeat） | 小節の1拍目。アクセント位置 |
| 拍子（meter） | 1小節あたりの拍数（4/4 = 4、3/4 = 3） |
| BPM | 1分あたりの拍数 |
| DoA（Direction of Arrival） | マイクアレイによる音源方向。本機は**直線アレイのため約180°** |
| 帯域エネルギー | 低域（キック/bass 40–150Hz）／中域／高域（ハイハット 4–9kHz）の強度 |
| dry-run | 実機に接続せずノードグラフのみ動作させるモード。開発・CI 用 |

---

## 3. システム全体アーキテクチャ

### 3.1 重要な前提：ROS 2 は「ホストPC上」で動かす

Reachy Mini Wireless のオンボード CM4 は計算資源が限られる（センサ取得・動作再生・軽い推論まで）。また SDK は **daemon に接続する**方式で、`connection_mode` で接続先を切り替える。よって:

- **ROS 2 グラフ（全ノード）はホスト PC（Mac/Linux）上で実行**
- ロボットへは SDK 経由で **USB（Lite: `localhost_only`）または ネットワーク（Wireless: `network`）** で接続
- Wireless の場合、マイク音声・カメラは WebRTC でホストへストリームされる

> この設計により、重い推論（BeatNet）をホスト側で実行でき、ロボット側の負荷を増やさない。

### 3.2 ノードグラフ

```
                    ┌───────────────────────────────────────────────┐
                    │              reachy_music_bringup             │
                    │        (launch / params / 記録・可視化)        │
                    └───────────────────────────────────────────────┘
                                          │
   ┌──────────────────────┐   AudioChunk   ┌────────────────────────┐
   │     mic_source       │───────────────>│      beat_tracker      │
   │                      │                │                        │
   │ ・Reachy Mini SDK     │  MicHealth     │ ・前処理(帯域分割)      │
   │   で4マイクを取得      │───────────┐    │ ・AI拍/ダウンビート推論  │
   │ ・無音検知→XMOS自動復旧│           │    │ ・テンポ/位相推定(PLL)  │
   │ ・DoA / 発話検出      │  SoundSource│    │ ・拍イベント生成        │
   └──────────┬───────────┘───────────┼───>└───────────┬────────────┘
              │                       │                │ MusicFeatures / BeatEvent
              │                       │                v
              │                       │    ┌────────────────────────┐
              │                       │    │    motion_director     │
              │                       │    │                        │
              │                       │    │ ・位相ロックドループ     │
              │                       │    │ ・レイヤ合成(下記§7.4)  │
              │                       │    │ ・50Hz で set_target() │
              │                       │    │ ・安全クランプ          │
              │                       │    └───────────┬────────────┘
              │                       │                │ ReachyTarget
              │                       │                v
              │                       │    ┌────────────────────────┐
              │                       └───>│    robot_bridge        │
              │                            │ ・SDKラッパ(唯一の出口) │
              │                            │ ・set_target/goto_target│
              │                            │ ・非常停止 / disable     │
              │                            └───────────┬────────────┘
              │                                        │ (SDK)
              │                                        v
              │                                  Reachy Mini 実機
              │
              └──> ┌────────────────────────┐
                   │   feature_recorder     │  rosbag2 + CSV
                   │  (レポートのグラフ用)    │  ← /music/* を記録
                   └────────────────────────┘
```

### 3.3 設計原則

1. **SDK に触れるのは `robot_bridge` だけ。** 他ノードは SDK を import しない。これにより dry-run・単体テストが可能になる。
2. **入出力はすべてトピック/サービスで定義。** ノード間の結合はメッセージのみ。
3. **音源は交換可能。** 実マイク / 合成クリック音源（テスト用）を同一インタフェースで差し替え。
4. **AI 部分は交換可能。** ベースライン（librosa）と本命（BeatNet）を同じ `MusicFeatures` で出力し、後から差し替え。
5. **安全側に倒す。** 角度・速度のクランプ、起動時と終了時の姿勢復帰、非常停止サービス。

---

## 4. リポジトリ / パッケージ構成

ROS 2 ワークスペースとして構成する。

```
reachy_music_ws/
├── README.md                    # 概要・セットアップ・実行手順
├── docs/
│   ├── DESIGN.md                # 本書
│   ├── HARDWARE.md              # マイク不具合の切り分け手順
│   └── REPORT.md                # レポート原稿(提出時にPDF化)
├── src/
│   ├── reachy_music_interfaces/ # カスタムメッセージ / サービス定義
│   │   ├── CMakeLists.txt
│   │   ├── package.xml
│   │   ├── msg/
│   │   │   ├── AudioChunk.msg
│   │   │   ├── MicHealth.msg
│   │   │   ├── SoundSource.msg
│   │   │   ├── MusicFeatures.msg
│   │   │   ├── BeatEvent.msg
│   │   │   └── ReachyTarget.msg
│   │   └── srv/
│   │       ├── SetEnabled.srv
│   │       └── Calibrate.srv
│   │
│   ├── reachy_music_ros2/       # 本体（ament_python）
│   │   ├── package.xml
│   │   ├── setup.py
│   │   ├── setup.cfg
│   │   ├── requirements.txt
│   │   ├── config/
│   │   │   ├── params.yaml
│   │   │   └── choreography.yaml
│   │   ├── launch/
│   │   │   ├── system.launch.py         # フル起動
│   │   │   ├── develop.launch.py        # dry-run(合成音源)
│   │   │   └── mic_only.launch.py       # マイク単体確認
│   │   └── reachy_music_ros2/
│   │       ├── __init__.py
│   │       ├── robot_bridge.py          # SDK ラッパ（唯一の出口）
│   │       ├── mic_source_node.py
│   │       ├── beat_tracker_node.py
│   │       ├── motion_director_node.py
│   │       ├── synthetic_source_node.py # テスト用クリック音源(CI)
│   │       ├── feature_recorder_node.py # rosbag/CSV 記録
│   │       ├── beat_backends/
│   │       │   ├── base.py              # BeatBackend 抽象
│   │       │   ├── librosa_backend.py   # ベースライン
│   │       │   └── beatnet_backend.py   # 本命(AI)
│   │       ├── choreography.py          # 動作生成（工夫ポイント）
│   │       └── mic_check.py             # 事前診断CLI(--fix)
│   │
│   └── reachy_music_bringup/    # 設定・可視化・デモ補助(任意)
│
├── test/                        # pytest / launch_testing
└── tools/
    ├── install_deps.sh
    └── udev/99-reachy-mic.rules # USB autosuspend 無効化
```

---

## 5. インターフェース設計

### 5.1 メッセージ定義

`reachy_music_interfaces/msg/AudioChunk.msg`
```
std_msgs/Header header
float32[] data          # モノラル float32, 16kHz
uint32 sample_rate      # 16000
```

`reachy_music_interfaces/msg/MicHealth.msg`
```
std_msgs/Header header
bool ok                 # false = 全ゼロ(既知不具合)を検知
float32 rms             # 直近ブロックのRMS
bool recovering         # XMOSリブート等の復旧動作中
uint8 reboot_count
```

`reachy_music_interfaces/msg/SoundSource.msg`
```
std_msgs/Header header
float32 doa_angle       # rad, 0 = 正面, 範囲は直線アレイの~±90deg
bool speech_detected
float32 confidence
```

`reachy_music_interfaces/msg/MusicFeatures.msg`
```
std_msgs/Header header
float32 tempo_bpm
float32 beat_phase      # 0..1, 現在の拍内位相（推定）
float32 beat_confidence # 0..1
bool    downbeat        # 直近が小節頭か
uint8   beats_per_bar   # 0=不明, 3, 4, ...
uint8   bar_position    # 1..beats_per_bar（0=不明）
float32 energy_low      # 0..1
float32 energy_mid      # 0..1
float32 energy_high     # 0..1
float32 spectral_flux   # 立ち上がり（サビ検出等に利用）
```

`reachy_music_interfaces/msg/BeatEvent.msg`
```
std_msgs/Header header
bool  is_downbeat
uint8 bar_position
float32 strength        # 0..1
```

`reachy_music_interfaces/msg/ReachyTarget.msg`
```
std_msgs/Header header
float32[16] head_pose      # 4x4 行優先（SDK の head pose）
float32[2]  antennas_rad   # [右, 左]
float32     body_yaw_rad
bool        enabled
```

### 5.2 トピック / サービス一覧

| 名前 | 型 | 方向 | QoS | 既定レート | 備考 |
|---|---|---|---|---|---|
| `/music/audio` | `AudioChunk` | mic_source → beat_tracker | SensorData(depth=5) | 約 20 Hz(1024 samples) | リングバッファ |
| `/music/sample_rate` | `std_msgs/Float32` | mic_source → 全 | TransientLocal(1) | 起動時1回 | latched |
| `/music/mic_health` | `MicHealth` | mic_source → 監視 | Reliable(10) | 20 Hz | 異常検知の主信号 |
| `/music/sound_source` | `SoundSource` | mic_source → motion_director | Reliable(10) | 5 Hz | DoA |
| `/music/features` | `MusicFeatures` | beat_tracker → motion_director, recorder | Reliable(10) | 10 Hz | 推論結果 |
| `/music/beat` | `BeatEvent` | beat_tracker → motion_director | Reliable(20) | 拍ごと | 位相リセット |
| `/reachy/target` | `ReachyTarget` | motion_director → robot_bridge | Reliable(1) | 50 Hz | 最新値のみ意味を持つ |
| `/reachy/state` | `sensor_msgs/JointState`(近似) or 独自 | robot_bridge → 監視 | Reliable(10) | 10 Hz | テレメトリ |
| `/reachy_music/enable` | `SetEnabled`(srv) | 外部 → 全 | - | 任意 | 有効化/停止 |
| `/reachy_music/calibrate` | `Calibrate`(srv) | 外部 → mic_source | - | 任意 | ノイズフロア測定 |
| `/reachy_music/emergency_stop` | `std_msgs/Empty` | 外部 → robot_bridge | Reliable(1) | 任意 | 即トルク切/姿勢復帰 |

> **QoS の注意**: `/music/audio` は高頻度のため SensorData 系（best-effort, depth小）で遅延を優先する。`/reachy/target` は depth=1 とし、古い目標値を捨てて常に最新を使う。

### 5.3 パラメータ（`config/params.yaml` 骨子）

```yaml
mic_source:
  ros__parameters:
    connection_mode: ""        # ""=auto, localhost_only(Lite), network(Wireless)
    chunk_samples: 1024
    channels: 2
    # --- 自己修復（既知不具合対策）---
    autorecover: true
    hard_silence_rms: 1.0e-6   # 完全な無音を「ハード不良」と判定するしきい値
    silence_reboot_after_s: 4.0
    reboot_cooldown_s: 30.0
    max_reboots: 3
    # --- DoA ---
    doa_rate_hz: 5.0

beat_tracker:
  ros__parameters:
    backend: beatnet           # librosa | beatnet
    window_seconds: 6.0        # librosa backend 用
    analysis_rate_hz: 10.0
    min_bpm: 60.0
    max_bpm: 180.0
    beatnet_model: 1           # 1=オンライン(B-1), 2=オフライン(B-2)
    device: cpu

motion_director:
  ros__parameters:
    rate_hz: 50.0
    # レイヤ重み
    w_sway: 0.6
    w_bob: 0.5
    w_accent: 0.8
    w_attention: 0.7
    # 振幅
    sway_deg: 22.0
    bob_mm: 8.0
    antenna_deg: 42.0
    doa_yaw_sign: 1.0          # 頭が逆を向く場合 -1.0
    # 安全
    max_head_yaw_deg: 35.0
    max_head_pitch_deg: 15.0
    max_body_yaw_deg: 60.0
    max_rate_deg_per_s: 200.0

feature_recorder:
  ros__parameters:
    out_dir: ~/reachy_logs
    format: both               # bag | csv | both
    bag_topics: [/music/features, /music/beat, /music/mic_health, /reachy/target]
```

---

## 6. ハードウェア前提と既知不具合への設計対応

### 6.1 マイク無音不具合（最重要リスク）

**症状**: `get_audio_sample()` が**厳密に全ゼロ**（peak `0.000000`）を返す。一方で **DoA とスピーカーは正常**に動く。つまり「音声ストリームだけ」が死ぬ。関連 Issue: #770（macOS）、#845（Linux/Jetson）、#820（macOS 26）、#838（Windows 入力音量0%）。

**設計上の決定的な利点**: 症状が「静かな部屋」ではなく**厳密なゼロ**であるため、**ソフトウェアで確実に検出できる**。→ 検出 → 自動復旧を実装する。

**対策（多層防御）**

| 層 | 対策 | 実装先 |
|---|---|---|
| L0 物理 | マイクFPCリボンの向き（`Main Board` 面を基板側へ）、オーディオファーム ≥ 2.1、**xHCI/USB3ポートに接続** | `docs/HARDWARE.md` の手順 |
| L1 OS | USB autosuspend 無効化（udev ルール）、PulseAudio を迂回し `hw:<card>,0 16kHz 2ch S16_LE` で開く | `tools/udev/99-reachy-mic.rules` |
| L2 事前診断 | 起動前に `mic_check` で peak/RMS を測定し、異常なら手順を提示 | `mic_check.py` |
| L3 実行時 | RMS を常時監視し、`< hard_silence_rms` が `silence_reboot_after_s` 継続したら **XMOS を USB 制御でリブート → 録音再開 → 再測定** | `mic_source_node.py` |
| L4 縮退運転 | 復旧失敗時は `/music/mic_health.ok=false` を出し、`motion_director` は**音楽動作を停止して待機姿勢**（暴走しない） | 各ノード |

**XMOS リブート API（SDK 依存・要検証）**
```python
from reachy_mini.media.audio_control_utils import init_respeaker_usb
r = init_respeaker_usb()
r.write("REBOOT", [1])
r.close()
time.sleep(5.0)   # チップ再起動待ち
# → stop_recording() / start_recording() でキャプチャを再開
```
> SDK バージョンにより `init_respeaker_usb` のパス/挙動が変わりうる。`mic_check` の実行で**必ず実機検証**すること。API が異なる場合は `docs/HARDWARE.md` に代替手順（USB の物理抜き差し、`uhubctl` によるポート電源再投入）を記載。

### 6.2 その他の制約

| 項目 | 内容 | 設計影響 |
|---|---|---|
| 自由度 | 頭 6-DOF（Stewart）+ 体 yaw + アンテナ2 | **腕が無い**前提で動作を設計。表現は頭・体・アンテナに限定 |
| マイク | 直線4素子（reSpeaker XVF3800 / XMOS） | DoA は約180°。後方は区別不可 → 「正面〜左右」の注意表現に留める |
| サンプルレート | 入力 16kHz | 高域帯域は 9kHz まで。ナイキスト注意 |
| ハウリング | 自身のスピーカーで鳴らすと自分のマイクに入る | **音楽は外部スピーカーから再生**する運用を必須とする（README/動画で明記） |
| 制御経路 | `set_target()` は高頻度制御用、`goto_target()` は 0.5s 以上の補間用 | 拍同期は `set_target`、決めポーズは `goto_target` |

---

## 7. アルゴリズム設計

### 7.1 音響前処理（`mic_source` / `beat_tracker` 共通）

- 入力: 16kHz モノラル float32
- リングバッファ: 直近 `window_seconds + 1` 秒
- 帯域エネルギー: FFT により 3 帯域を算出（低域 40–150Hz、中域 150–2000Hz、高域 4–9kHz）。対数圧縮＋**適応正規化**（移動最大値で 0..1 に）

### 7.2 AI による拍・ダウンビート・拍子推定（差別化の中核）

**2バックエンド構成**。`BeatBackend` 抽象を挟み、出力は常に `MusicFeatures` に正規化する。

| backend | 手法 | 出力 | 位置づけ |
|---|---|---|---|
| `librosa` | オンセット強度 + 動的計画法（非因果のため窓ずらしで擬似オンライン） | BPM, 拍 | **ベースライン／フォールバック** |
| **`beatnet`（既定）** | **CRNN + パーティクルフィルタ**（リアルタイム・joint 推定） | 拍, **ダウンビート**, テンポ, **拍子(meter)** | **本命（AI 推論）** |

> BeatNet はニューラルネット（CRNN）による推論であり、これが講義要件「AI 活用」の根拠となる。論文: ISMIR 2024（BeatNet+）等。`pip install BeatNet`。
> 代替: madmom（`RNNBeatProcessor(online=True)` + `DBNDownBeatTrackingProcessor`）。

**ダウンビート・拍子が取れることの価値**: 「小節の1拍目だけ大きく動く」「3/4 と 4/4 で振付を切り替える」が可能になり、**既存の“音楽で踊る系”アプリとの差別化**が明確になる。

### 7.3 位相ロックドループ（PLL）による拍同期

拍イベントは離散的に届くため、そのままでは 50Hz 制御に使えない。内部で**連続位相**を生成し、検出拍で補正する。

```
毎制御周期 (dt = 1/50 s):
    phase ← phase + dt * (bpm / 60)
    phase ← phase mod 1

拍イベント受信時 (BeatEvent):
    err   ← 最短角度差(検出位相 − phase)      # 0 近傍で安定
    phase ← phase + Kp * err                  # 位相引き込み (Kp ≒ 0.3)
    bpm   ← bpm   + Ki * err                  # 周期微調整 (Ki ≒ 0.1, クランプ有)
```
- 補正量は**クランプ**し、外乱（拍検出ミス）で暴れないようにする
- `beat_confidence` が低いときは `Kp, Ki` を縮退（＝自由走行）

### 7.4 動作生成レイヤ（`choreography.py` / 工夫ポイント）

**4レイヤの合成**とし、各層の重みをパラメータで調整可能にする。これが「創造性」の記載対象。

| レイヤ | 駆動入力 | 生成する動き |
|---|---|---|
| **① 周期（base）** | `beat_phase` | 左右スウェイ（頭yaw/roll、体yaw）、拍ごとの上下バウンス（頭z、pitch） |
| **② アクセント（accent）** | `BeatEvent`（`strength`, `is_downbeat`） | 拍で減衰インパルス。**ダウンビートは振幅×2**、3拍子なら円弧を3分割 |
| **③ 強度（energy）** | `energy_low/mid/high` | 全体振幅のスケーリング。**低域=体の上下／高域=アンテナの振り**（音楽の“分解”を見せる） |
| **④ 注意（attention）** | `SoundSource.doa_angle` | 音源方向へ頭・体の yaw をブレンド（発話検出時のみ、時定数付きで滑らかに） |

**出力**（すべてクランプ後）:
```
head      : 4x4 pose (create_head_pose(z=..., pitch=..., yaw=..., roll=...))
antennas  : [右, 左] (rad)
body_yaw  : rad
```

**楽曲構造への対応（加点狙い）**: `spectral_flux` の立ち上がりでサビ/セクション変化を検出し、レイヤ重みを切り替える（例: Aメロ=控えめ、サビ=大振り）。

### 7.5 制御ループ

- レート: **50 Hz**（`dt = 20 ms`）
- 呼び出し: `robot_bridge.set_target(head, antennas, body_yaw)`
- 例外処理: SDK 例外時はその周期をスキップし、3回連続失敗で `/reachy/state` に異常を出して縮退
- 起動時: `wake_up()` → 既定姿勢へ `goto_target(duration=1.0)`
- 終了時: `goto_target` で待機姿勢へ戻してから `goto_sleep()`（姿勢を残さない）

### 7.6 遅延バジェット（目標）

| 区間 | 目標 | 備考 |
|---|---|---|
| マイク取得（ブロック） | 10–30 ms | 1024 samples @16kHz = 64 ms だが、ブロック単位で見ると実効遅延は小 |
| 帯域エネルギー算出 | < 2 ms | FFT 1回 |
| 拍推論（BeatNet, CPU） | 30–80 ms | ブロック単位処理 |
| 制御周期 | 20 ms | 50 Hz |
| **体感合計** | **< 150 ms** | `beat_phase` の予測により体感同期はさらに向上 |

---

## 8. 実装フェーズ計画（マイルストーン）

| # | 内容 | 完了条件（DoD） | 目安 |
|---|---|---|---|
| **M0** | 環境構築 | ROS 2 導入・`colcon build` 成功・`pip install reachy-mini BeatNet` 成功・**`mic_check --fix` で peak>0.01 を確認** | 1–2 日 |
| **M1** | `reachy_music_interfaces` + `mic_source` | 実機マイクの音が `/music/audio` に流れる。`/music/mic_health` が ok=true。人工的に黙らせると ok=false → 自動復旧が発火 | 2–3 日 |
| **M2** | `beat_tracker`（librosa backend） | クリック音源・実音楽で `/music/features.tempo_bpm` が妥当（±5 BPM）。`/music/beat` が拍ごとに発火 | 2 日 |
| **M3** | `motion_director` + 実機初回エンドツーエンド | 実機が音楽に合わせて動く。**この時点で課題の合格条件を満たす** | 2–3 日 |
| **M4** | BeatNet backend へ差し替え | ダウンビート/拍子が出力され、1拍目が強調される。3/4 と 4/4 で動作が変わる | 2–3 日 |
| **M5** | DoA 注意レイヤ + 自己修復の作り込み | 手拍子・話しかけに反応してそちらを向く。無音不具合からの自動復旧が実証できる | 2 日 |
| **M6** | 仕上げ・収録・レポート | 動画（1–3分）・レポートPDF・GitHub public 完成 | 3 日 |

> **重要**: M3 の時点で「合格条件（動画＋提出物）」を満たす。M4 以降は「加点」の積み上げ。**締切前に M3 を必ず確保**し、以降は常に提出可能な状態を保つ。

---

## 9. テスト・検証計画

| 種別 | 方法 | 対象 |
|---|---|---|
| 単体 | `pytest`。`Choreography.step()` に既知入力を与え、出力の範囲・決定性・クランプを検証 | choreography, PLL |
| 単体 | `BeatBackend` を合成クリック（120/90/150 BPM、4/4・3/4）で評価し、BPM 誤差とダウンビート位置を検証 | beat_tracker |
| 結合 | `synthetic_source_node`（クリック音源をトピックに流す）で**実機なしにグラフ全体**を起動 | 全ノード |
| 縮退 | `/music/mic_health.ok=false` を注入し、`motion_director` が停止して待機姿勢になることを確認 | 安全設計 |
| 実機 | `ros2 topic echo /music/features` と実際の楽曲を聴き比べ。`rosbag2` 記録に対しオフラインの基準値と比較 | 統合 |
| 負荷 | Wireless 接続で 10 分連続運転し、フレーム落ち・発熱・切断の有無を確認 | 統合 |

**再現性のための記録**: `feature_recorder` が `/music/*` と `/reachy/target` を rosbag2 + CSV に保存する。これをレポートの**グラフ（BPM 推移、帯域エネルギー、関節角度）**に用いる → 「工夫点」を定量的に示せる。

---

## 10. リスクと対策

| リスク | 影響 | 対策 |
|---|---|---|
| マイクが全ゼロ（既知不具合） | デモ不能 | §6.1 の L0–L4 多層防御。`mic_check` を収録前に必須化 |
| BeatNet の推論が遅い/不安定 | 同期ズレ | まず M3 で librosa 版を完成させ、BeatNet は差し替え可能に。フォールバックを常備 |
| ダウンビート誤検出 | 動作が不自然 | `beat_confidence` で重み付け、誤検出時は周期レイヤのみで動作 |
| ハウリング | ノイズで推論破壊 | 外部スピーカー運用を必須化。AEC 有効化を併用 |
| Wireless の通信遅延/切断 | 動作停止 | 有線を優先。`/reachy/state` の異常で縮退、復帰ロジックを実装 |
| SDK の API 変更 | ビルド/実行不能 | `robot_bridge` に SDK 依存を集約。バージョンを requirements で固定 |
| 締切超過 | 不合格 | M3 を早期に完成させ、常時提出可能な状態を維持 |

---

## 11. Claude Code への実装指示

### 11.1 進め方

1. **本ドキュメントを仕様とする。** 逸脱が必要な場合は先に理由を提示し、承認を得る。
2. **マイルストーン単位（M0→M6）で進める。** 各 M の完了時に、実行したコマンドと結果（ログ/スクリーンショット）を報告する。
3. **各コミットは動作する状態にする。** コミットメッセージは日本語または英語で、`feat:`, `fix:`, `docs:` を用いる。
4. **実機が無い環境では dry-run / synthetic source でテストを完結させる。** 実機確認が必要な項目は、ユーザーが実行する手順として明記する。

### 11.2 コーディング規約

- Python 3.12、ROS 2 は Humble を基準（Jazzy でも動くよう distro 依存を避ける）
- `rclpy` のノードは `Node` を継承し、`declare_parameter` で全パラメータを宣言（未宣言パラメータは使用禁止）
- 型ヒントを付ける。`logging` は ROS の logger に統一
- **グローバル変数・ハードコード禁止**。数値はすべてパラメータ化
- 例外は握りつぶさず、必ずログを出す（ただし制御ループは落とさない）
- `robot_bridge.py` 以外で `reachy_mini` を import しない

### 11.3 禁止事項

- **実機のシリアル番号・IP・氏名・所属・メールアドレスをコード/ログ/動画/レポートに含めない**（講義の注意事項。OmniCampus アカウント名のみ可）
- 既存の Reachy Mini コミュニティアプリ（`reachy_mini_speaker`, `dj-reachy`, `reachy-dance-duo` 等）のコードをコピーしない。**参考にする場合も、本設計のインタフェースで新規実装する**
- 音楽の権利処理が必要な音源を動画に使用しない（**ロイヤリティフリー or 自作 or 自身の演奏**）
- ロボットの安全限界を超える角度・速度を指令しない（必ずクランプ）

### 11.4 検証コマンド（各フェーズで実行）

```bash
# ビルド
colcon build --symlink-install && source install/setup.bash

# テスト
colcon test && colcon test-result --verbose

# マイク事前確認（実機が必要）
python3 -m reachy_music_ros2.mic_check --fix

# 実機なしでグラフ起動
ros2 launch reachy_music_ros2 develop.launch.py

# 実機で起動
ros2 launch reachy_music_ros2 system.launch.py

# 監視
ros2 topic hz /music/audio
ros2 topic echo /music/mic_health
ros2 topic echo /music/features
ros2 run rqt_graph rqt_graph

# 記録（レポート用）
ros2 bag record -o ~/reachy_logs/$(date +%Y%m%d_%H%M%S) \
  /music/features /music/beat /music/mic_health /reachy/target
```

### 11.5 完了の定義（Definition of Done）

- 実機が**マイクから音楽を聴いて**、拍に同期して動作する（M3）
- ダウンビート/拍子が `MusicFeatures` に出力される（M4）
- 無音不具合からの**自動復旧が実機で実証**される（M5）
- `colcon test` が全て通る
- README に、第三者が 30 分以内で再現できる手順が記載されている
- 1〜3分の動画、レポート PDF、public な GitHub リポジトリが揃っている

---

## 12. 提出物仕様

### 12.1 提出物

| # | 提出物 | 形式 | 備考 |
|---|---|---|---|
| 1 | レポート | PDF | ファイル名: **`説明資料_PAI最終課題_omnicampusアカウント名.pdf`** |
| 2 | コード一式 | GitHub | **必ず public** |
| 3 | 動画 | MP4 / YouTube | 1〜3分。倍速時は明記 |

### 12.2 動画要件

- 長さ **1分〜3分**。倍速使用時は **動画内または概要欄に「2倍速」等と明記**
- YouTube タイトル: **`PAI最終課題_omnicampusアカウント名`**
- 公開設定: **限定公開（必須・最低条件）／公開（推奨・優秀生選出で加点）**
- 「子ども向け動画」「年齢制限」は **いいえ**
- 「インスタントプレミアム公開」に**チェックしない**
- 予約公開を使う場合、**締切までに公開日時を設定**
- **採点完了まで削除・非公開に変更しない**

**推奨構成（約2分30秒）**
1. 0:00–0:15 課題の狙い（1行）とシステム構成図の提示
2. 0:15–0:35 マイクで聴いている様子（ロボットと外部スピーカーが同一画面に写る）
3. 0:35–1:30 実演①: 拍同期（テンポの異なる2曲で切り替わることを示す）
4. 1:30–1:55 実演②: ダウンビート強調／拍子の違い（3拍子 vs 4拍子）
5. 1:55–2:15 実演③: 音源方向への反応（手拍子・声）
6. 2:15–2:30 苦労点とその解決（**マイク全ゼロ不具合の自動復旧**を画面で示す）

### 12.3 レポート記載項目

1. 課題の概要と目的
2. システム構成（ノードグラフ図、トピック表）
3. 使用技術: ROS 2 / Reachy Mini SDK / BeatNet（AI 推論）
4. **工夫した点**（加点の記載欄）
   - Reachy Mini に **ROS 2 ノードが無いため自前でブリッジを設計**したこと
   - **AI（CRNN）によるダウンビート・拍子推定**を動作生成に接続したこと
   - **低位相ロックドループ**により 50Hz 制御で拍同期を実現したこと
   - **4マイクアレイの DoA** を使い「音がした方へ向く」を実現したこと
   - **既知のマイク全ゼロ不具合をソフトウェアで自動検出・自動復旧**したこと
   - `rosbag2` で記録したデータに基づく定量的評価
5. 考察・反省点（失敗した点と改善案。講義は**失敗作でも考察があれば優秀生対象になり得る**と明記）
6. 参考資料（Issue、SDK ドキュメント、論文等の URL）

### 12.4 注意事項

- 成果物（PDF・コード・動画）に**氏名・所属・メールアドレス等の個人情報を一切含めない**（OmniCampus アカウント名は可）
- 提出物は**受講者間で共有される可能性**がある → 秘密情報・個人情報を含めない

---

## 13. 未確定事項（実装時に確定させる）

| # | 事項 | 確認方法 |
|---|---|---|
| 1 | 保有機種（Lite / Wireless）と接続方式 | 起動ログと `connection_mode` の切替で確認 |
| 2 | XMOS リブート API の現行パス | `mic_check --fix` の実行ログ |
| 3 | オーディオファームのバージョン | SDK のバージョン取得 API / `docs/HARDWARE.md` |
| 4 | BeatNet のホスト CPU での実行速度（リアルタイム性） | 実測（1ブロックあたりの推論時間） |
| 5 | ホスト OS（macOS / Linux） | Linux を推奨（WebRTC クライアントは Linux が完全対応） |
| 6 | 使用楽曲（権利処理） | ロイヤリティフリー音源を確定 |

---

## 14. 参考資料

- Reachy Mini Python SDK — https://huggingface.co/docs/reachy_mini/SDK/python-sdk
- Reachy Mini 開発者向けガイド（AI エージェント用） — https://github.com/pollen-robotics/reachy_mini/blob/main/AGENTS.md
- Reachy Mini SDK リポジトリ — https://github.com/pollen-robotics/reachy_mini
- マイク全ゼロ不具合 #770 — https://github.com/pollen-robotics/reachy_mini/issues/770
- 同 #845（Linux） — https://github.com/pollen-robotics/reachy_mini/issues/845
- USB コントローラ起因のキャプチャ停止 #389 — https://github.com/pollen-robotics/reachy_mini/issues/389
- DoA サンプル（公式） — https://github.com/pollen-robotics/reachy_mini/blob/main/examples/sound_doa.py
- BeatNet（AI 拍/ダウンビート推定） — https://github.com/mjhydri/BeatNet
- madmom（代替・オンライン拍追跡） — https://madmom.readthedocs.io/
- Reachy Mini 仕様（Seeed） — https://wiki.seeedstudio.com/reachymini_getting_started/

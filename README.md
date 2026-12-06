# reachy_music — 音楽を聴いて踊る Reachy Mini

Reachy Mini が音楽を聴き、AI（[beat_this](https://github.com/CPJKU/beat_this)）で拍・ダウンビート（小節の頭）・拍子を推定して、拍に合わせて踊ります。
曲が変わると踊り方も変わります。ロボットの動きの遅れは実機で測り、先回りして打ち消しています。

- 動作確認: Reachy Mini Wireless（実機）と MuJoCo シミュレーター、macOS（Apple Silicon）
- ROS 2 は使わず、Python だけで動きます（uv で環境を再現）
- デモ動画: （公開後にリンクを追加）

## 特徴

- **AI で拍を聴く**: 直近 10 秒の音を 0.5 秒ごとにニューラルネット（beat_this）に通し、拍とダウンビートの時刻を求めます。そこから BPM・拍の位置・拍子（3拍子／4拍子）を推定します。
- **拍の時計（PLL）で同期**: 推定は 0.5 秒ごとですが、動きは 50 Hz で出します。推定に合わせて位相と周期を少しずつ補正する時計を回し、次の拍を予測します。
- **遅れの先回り**: 指令してから頭が動くまでの遅れ（実測で約 0.16 秒）の分だけ、未来の拍に合わせた動きを先に送ります。
- **曲ごとに変わる振付**: 首 6 種 × アンテナ 6 種 × 体 4 種（144 通り）から、曲が変わるたびにランダムに組み合わせを選びます。切り替えは小節の頭で、1拍かけて滑らかにつなぎます。
- **安全**: すべての指令を範囲と速度の上限で制限します。終了時は就寝姿勢に戻してから、モーターを無効にします。
- **音源を選べる**: 音声ファイル／Mac のマイク／ロボットのマイク
- **ロボット工学の観点からの分析**: 座標系・運動学（スチュワート機構の IK・FK・ヤコビアン）・動力学（必要トルク、応答の同定）を調べるツールつき。

## しくみ

```mermaid
flowchart LR
  A["音源<br/>ファイル / Mac のマイク / ロボットのマイク"] --> B["リングバッファ<br/>直近 12 秒"]
  B --> C["beat_this（AI）<br/>10 秒の窓を 0.5 秒ごとに推論"]
  C --> D["拍の格子の当てはめ<br/>BPM・拍の位置・拍子・信頼度"]
  D --> E["PLL<br/>拍の時計（50 Hz）"]
  E --> F["先読み<br/>0.16 秒先の拍"]
  F --> G["振付<br/>首・アンテナ・体の技を合成<br/>曲が変わったら選び直す"]
  G --> H["安全リミッタ<br/>範囲・速度の上限"]
  H --> I["Reachy Mini SDK<br/>set_target（50 Hz）"]
  I --> J[("CSV ログ")]
```

| 段階 | 内容 | ファイル |
|---|---|---|
| 音源 | 3種類の音源を同じ形（モノラル 16 kHz）でリングバッファに入れる | `audio_sources.py`, `ring_buffer.py` |
| 拍の推定 | 音量をそろえてから beat_this で推論し、拍の時刻に格子（等間隔、またはテンポが少しずつ変わる二次式）を当てはめる | `beat_tracker.py`, `beat_backends/` |
| 同期 | 推定のたびに位相と周期を補正する PLL。推定が途切れても数秒は自由走行する | `pll.py` |
| 振付 | 拍の位相だけで決まる「技」（純粋関数）を部位ごとに選んで合成する。拍で強めるアクセント、ダウンビートで2倍 | `moves.py`, `choreography.py` |
| ロボット | SDK に触るのはここだけ。`dry`（ログのみ）／`sim`／`real` を切り替える | `robot_bridge.py` |
| 記録 | 推定（BPM・拍子・信頼度）と、指令・実測の頭の姿勢を CSV に保存 | `recorder.py` |

### 曲が変わったときの切り替え

推定テンポが 12% 以上変わり、1 秒以上落ち着いたら「別の曲」とみなします。拍子の系統（2・4拍子系と3拍子）が 3 秒以上続けて変わった場合も同じです。どちらの場合も、次の小節の頭で技を選び直します。テンポが動いている途中や、曲の切れ目で拍子の推定が一瞬揺れたときには切り替えません。

## アーキテクチャと通信

AI の推論も振付も、すべて Mac 側で動きます。ロボットには自作のプログラムを入れず、Wi-Fi 経由で頭の目標姿勢を 50 Hz で送るだけです。

```mermaid
flowchart LR
  subgraph MAC["Mac（このプログラム）"]
    A["音源<br/>ファイル再生 / Mac のマイク"] --> B["推論スレッド<br/>beat_this（0.5 秒ごと）"]
    B -- "最新の推定" --> C["制御ループ 50 Hz<br/>PLL → 振付 → 安全リミッタ"]
    C --> SDK["Reachy Mini SDK"]
  end
  subgraph ROBOT["Reachy Mini Wireless（ロボット内蔵の Linux）"]
    D["デーモン（FastAPI, ポート 8000）<br/>50 Hz の制御ループ<br/>IK: 姿勢 → 7 関節 / FK: 関節 → 姿勢"]
    M["WebRTC（GStreamer）<br/>マイク・カメラ"]
    D -- "シリアル通信" --> S["サーボモーター 9 個<br/>体 1・首 6・アンテナ 2"]
  end
  SDK -- "WebSocket /ws/sdk（JSON）<br/>目標姿勢 50 Hz" --> D
  D -- "関節角・頭の姿勢 50 Hz" --> SDK
  SDK -. "HTTP: 状態・更新" .-> D
  M -. "音声（ロボットのマイクを使うとき）" .-> A
```

- **指令と状態は WebSocket 1 本**（`ws://<ホスト>:8000/ws/sdk`、JSON）でやりとりします。
  - `set_target` は、頭の 4×4 同次変換行列（16 個の数値）、アンテナ 2 本の角度、体の回転をまとめて1通で送ります。
  - 返事を待たない「送りっぱなし」なので、ロボットは常に最新の指令を使い、遅れた指令が溜まることはありません。
  - ロボットからは、関節角と頭の姿勢が 50 Hz で届きます。SDK は最新の値だけを持ちます。
- **IK はロボット側で解きます。** Mac が送るのは頭の姿勢（世界座標）です。それをモーター 7 個の角度に直すのは、ロボット側のデーモンです。また、デーモンはモーターの角度から FK で頭の姿勢を求めて送り返します。ログの「実測」はこの値です。
- **HTTP の API** は、デーモンの状態、アプリが動いていないか、モーターの状態、ソフトの更新の確認に使います。
- **ロボットのマイク**は WebRTC（GStreamer、Opus で 20 ms ごとのパケット）で受け取ります。
  - SDK の受信バッファは 10 ms です。Wi-Fi では、締め切りに間に合わないパケットが捨てられ、音声の約 1% が失われていました（`tools/mic_check.py` で測定）。
  - 届いた分だけをつなげると、音声の時間が縮みます。その結果、BPM が高めに出て、拍の位置もずれます。
  - そこで、受信バッファを 80 ms に広げます（`robot.webrtc_latency_ms`。SDK の設定ファイルは書き換えず、このプロセスの中だけで変えます）。すると欠けはほぼなくなり、音は約 0.29 秒遅れで一定に届きます。
  - 欠けた分を GStreamer のバッファの時刻（PTS）を見て無音で埋める処理（`audio.fill_gaps`、`audio_timing.py`）も作りました。ただし PTS は到着に合わせて付け直された時刻で揺れるため、80 ms ではかえってずれます。そのため、既定では使いません。
- **遅れの内訳**: Mac とロボットの往復（ping）は 6〜15 ms です。それに対して、指令してから頭の実測が変わるまでは約 160 ms かかります。遅れのほとんどは、ロボット側の処理（20 ms 周期の制御ループ、モーターの読み書き、状態の配信）とサーボの応答によるものと考えられます。

## 動作環境

- macOS（Apple Silicon）。Apple M3 で確認しました。
- Python 3.12、[uv](https://docs.astral.sh/uv/)
- Reachy Mini Wireless（ロボット側のデーモン 1.15.1。SDK と同じ版にする）、または SDK 付属の MuJoCo シミュレーター
- ロボットがなくても、`dry` モード（ログのみ）で全体を動かせます。

## セットアップ

```bash
git clone https://github.com/centmount1/physical-ai-report.git
cd physical-ai-report
uv sync
```

- 仮想環境（`.venv/`）と uv のキャッシュ（`.uv-cache/`）は、プロジェクトの中に作られます。
- beat_this の学習済みモデルは、初回の実行時に `.cache/torch/` へダウンロードされます。
- 実機のホスト名や IP アドレスは、`config/local.yaml`（git の管理外）に書くか、`--host` で渡します。

```yaml
# config/local.yaml
robot:
  host: reachy-mini.local   # または IP アドレス
```

## 使い方

### 1. デモ曲を作る（著作権の心配のない合成曲。拍の正解つき）

```bash
uv run python tools/make_songs.py
```

`media/songs/` に次の曲（WAV）と、拍の正解（`*.beats.csv`）ができます。

| 曲 | 内容 |
|---|---|
| `song1_pop_96` | ゆったりポップ 96 BPM |
| `song2_house_128` | ハウス 128 BPM |
| `song3_waltz_108` | ワルツ（3拍子）108 BPM |
| `song4_tempo_steps` | テンポが段階的に変わる 90 → 130 → 105 BPM |
| `song5_accelerando` | だんだん速くなる 90 → 150 BPM |
| `medley_demo` | 4曲メドレー（約 88 秒）: ポップ 96 → ハウス 128 → ワルツ 108 → 速いポップ 150 |

### 2. ロボットなしで動かす（dry-run）

```bash
uv run reachy-music --audio file --wav media/songs/medley_demo.wav
```

曲を Mac で再生しながら推定し、BPM・拍子・選んだ技を画面に表示します。指令はログ（`logs/<日時>/`）に残ります。

### 3. シミュレーターで動かす

```bash
scripts/sim.sh viewer        # 端末 1: MuJoCo のシミュレーターを起動（画面なしなら引数なし）
uv run reachy-music --robot sim --audio file --wav media/songs/medley_demo.wav   # 端末 2
```

### 4. 実機で動かす

ロボットの電源を入れ、同じネットワークにつなぎます。ダッシュボードでアプリを動かしている間は使えないので、止めておきます。起動するとモーターを有効にして起き上がり、終了時（曲の終わり、`--duration`、Ctrl-C）は就寝姿勢に戻ってからモーターを無効にします。

```bash
# 音声ファイルを Mac で再生しながら
uv run reachy-music --config config/real.yaml --audio file --wav media/songs/medley_demo.wav

# Mac のマイクで聴く（音楽は別の機器で流す）
uv run reachy-music --config config/real.yaml --config config/host_mic.yaml

# ロボットのマイクで聴く（WebRTC。静止していれば使えるが、踊ると自分の動きの音で拍が取れなくなる。参考）
uv run reachy-music --config config/real.yaml --config config/reachy_mic.yaml
```

SDK の匿名の利用統計を送らない場合は、`DO_NOT_TRACK=1 REACHY_MINI_TELEMETRY=0` を付けて実行します。

### よく使うオプション

| オプション | 内容 |
|---|---|
| `--set choreo.seed=3` | 技の選び方を固定する（動画の撮り直しで同じ踊りにしたいとき） |
| `--set choreo.style_mode=fixed --set choreo.head_move=nod` | 技を固定する（首 `sway nod tilt circle bounce look`、アンテナ `mirror lean flap wave ping tick`、体 `bar half twist still`） |
| `--backend metronome --bpm 120` | AI を使わず固定テンポで動かす（ロボットの確認用） |
| `--duration 30` | 30 秒で終了する |
| `--lead 0.16` | 遅れの先回り時間 [s] |
| `--set KEY=VALUE` | 任意の設定を上書きする（全項目は `config/default.yaml`） |

## ツール

| コマンド | 内容 |
|---|---|
| `uv run python tools/make_songs.py` | デモ曲と拍の正解を作る |
| `uv run python tools/eval_offline.py media/songs/*.wav` | 本番と同じ窓推論を曲ファイルに走らせ、正解と比べる（ロボット不要）。区間ごとの BPM 誤差、拍子の正解率、位相の誤差、テンポが変わってから追いつくまでの時間を表示。`--drop 0.01 --drop-handling compress` または `fill` で、ロボットのマイクで起きる音声の欠けを再現 |
| `uv run python tools/robot_check.py --robot real` | 起床 → 正面で静止 → 首振りの正弦波で指令 → 実測の遅れを測る → 就寝。`--poses` で各軸の向きを1つずつ確認 |
| `uv run python tools/mic_check.py --source host_mic --play <曲>` | 音の入力経路の遅れを測る（再生した音と録音の相互相関）。2 秒ごとの遅れの変化から、失われた音声の割合も求める。`--source reachy --probe` でロボットのマイクも（`--jitter-ms`、`--fill` / `--no-fill` で比較）。`--analyze <録音.npz>` で保存した録音を後から調べる |
| `uv run python tools/plot_logs.py --run logs/<日時> ...` | 実行ログから、テンポの追従と技の切り替え、拍との同期（頭が一番下がる時刻と拍のずれ）の図を作る |
| `uv run python tools/robotics_analysis.py --logs logs/<日時> ...` | 座標系・運動学・動力学の分析（下記）。実機のダンスのログを渡すと、応答のモデルも当てはめる |

## ロボット工学の観点から

`tools/robotics_analysis.py` で、SDK の運動学と MuJoCo モデル、実機のログを使って次のことを確かめました。

- **座標系**:
  - 頭の姿勢は 4×4 の同次変換行列（世界座標）で表します。x が前、y が左、z が上です。
  - 回転は R = Rz(yaw)·Ry(pitch)·Rx(roll) です。pitch を正にすると下を向き、roll を正にすると右に傾き、yaw を正にすると左を向きます。
  - 体を回しても、頭は世界座標で指定した向きを保ちます。スチュワート機構が逆向きに回って打ち消すためです。そのため、体と首の振付を別々に設計できます。
- **運動学**:
  - 首はスチュワート機構です。モーター6個（アーム 40 mm、ロッド 85 mm）で頭の6自由度を動かします。IK は解析解、FK はニュートン法で解きます。
  - 正面でのヤコビアンを見ると、z（上下）は 1 mm あたり各モーター ±1.33°、yaw は 1° あたり全モーター同じ向きに 0.30° です。yaw だけ可動範囲を広く取れるのはこのためです。
  - 条件数は正面で 4.5、全スタイルの振付で最大 5.8 です。特異姿勢から十分に離れています。
- **動力学**:
  - 頭（0.28 kg、慣性モーメント 5〜8×10⁻⁴ kg·m²）を剛体とみなし、ニュートン・オイラーの式で必要な力とモーメントを求めました。それをヤコビアンの転置でモーターのトルクに直しました。
  - 最速のテンポでも、トルクは最大 0.055 N·m です。その大半は重力を支える分で、慣性の分は 0.02 N·m 以下でした。正面での重力の分は、MuJoCo で求めた静止トルクと 10〜20% の差で一致しました。
  - 実機の指令 → 実測の応答（ダンスのログ 26 区間）には、「むだ時間 104 ms + 一次遅れ 72 ms」のモデルがよく合いました。遅れの主な原因は慣性ではなく、通信と制御だと考えられます。この遅れを、振付の先読み（0.16 秒）で打ち消しています。

## 結果（2026-12-06）

- **合成曲での評価**（`tools/eval_offline.py`）:
  - テンポが一定の区間では、BPM の誤差はほぼ 0、拍子の正解率は 100%、拍の位置の誤差は 3〜6 ms でした。
  - メドレーでは、推定 BPM の 96〜100% が正解の ±5 BPM 以内に入りました。曲が変わってから追いつくまでは 4〜8.5 秒でした。
- **実機**:
  - 音声ファイル（110 BPM）とメドレーで、拍に合わせて踊ることを目で確かめました。
  - Mac のマイクでも 128.0 BPM（信頼度 1.0）で同期しました。
  - メドレーでは各曲を 96.0 / 127.6 / 107.9（3拍子）/ 150.0 BPM と推定し、曲が変わるたびに技が切り替わりました（4回）。
  - 拍との同期（`tools/plot_logs.py`）: 指令は拍より 0.16 秒早く出しています。頭が一番下がる時刻（実測）は、96〜150 BPM の4曲すべてで拍から ±6 ms 以内でした。
  - 上の実機の結果は、音声ファイルを Mac で再生しながら解析したもの（`--audio file`）と、Mac のマイクで聴いたものです。
- **ロボットのマイクで起きる音声の欠け**（メドレー、`tools/eval_offline.py --drop`）:

  | 20 ms のパケットを捨てる割合 | 欠けた分の扱い | BPM 誤差の中央値（4曲） | 拍の位置の誤差（4曲） | 150 BPM の曲で ±5 以内 |
  |---|---|---|---|---|
  | 0% | — | −0.3〜0.0 | 0〜6 ms | 100% |
  | 1%（実測と同じくらい） | 詰める | +0.3〜+2.1 | 7〜16 ms | 100% |
  | 1% | 無音で埋める | −0.2〜0.0 | 0〜6 ms | 100% |
  | 3% | 詰める | +2.1〜+12.8 | 24〜62 ms | 16% |
  | 3% | 無音で埋める | −0.3〜0.0 | 0〜7 ms | 100% |

  詰めると BPM が高めに出て、拍の位置もずれます。無音で埋めると、欠けのない場合と同じ精度に戻ります。
- **ロボットのマイクの実測**（`tools/mic_check.py --source reachy --probe --seconds 20`、ロボットは静止）:

  | 受信バッファ | 欠けを無音で埋める | 2 秒ごとの遅れ | 失われた音声 |
  |---|---|---|---|
  | 10 ms（SDK の既定） | しない | 355 → 209 ms と階段状に減る | 約 0.9% |
  | 10 ms | する | 221〜238 ms | — |
  | 80 ms | しない | 286〜293 ms でほぼ一定 | ほぼ 0% |
  | 80 ms | する | 288〜302 ms（PTS の揺れで少しずれる） | — |

  受信バッファを 80 ms に広げるのがいちばん効きました。無音で埋める処理は、欠けが多いときだけ役に立ちます。
- **ロボットのマイクで聴いて踊る**（Mac から 15 cm でメドレーを再生、`--play --save-audio` で録った音を `tools/eval_offline.py` で正解と比較）:

  | 条件 | ±5 BPM 以内 | 拍の位置の誤差 |
  |---|---|---|
  | 曲ファイル（Mac が再生する音声をそのまま解析） | 96〜100% | 0〜6 ms |
  | ロボットのマイク・静止 | 96〜100% | 4〜13 ms |
  | ロボットのマイク・踊りながら | 0〜58% | 156〜200 ms（前半2曲） |

  踊ると、マイクに入る 200 Hz〜8 kHz の音が静止時より 15〜25 dB 大きくなりました（モーターや機構の音）。マイクは頭にあり音源のすぐ近くなので、拍の手がかりが埋もれます。そのため**本番は曲ファイルを Mac で再生しながら、その音声を解析します**（`--audio file`）。

## 設定ファイル

| ファイル | 内容 |
|---|---|
| `config/default.yaml` | すべての設定の既定値（説明つき） |
| `config/real.yaml` | 実機用（遅れの実測値と先読み時間） |
| `config/host_mic.yaml` | Mac のマイクを使うとき（入力の遅れ 0.05 秒） |
| `config/reachy_mic.yaml` | ロボットのマイクを使うとき（受信バッファ 80 ms での入力の遅れ 0.29 秒） |
| `config/local.yaml` | 手元だけの設定（ホスト名など。git の管理外） |

`default.yaml` → `local.yaml` → `--config`（複数可、書いた順）の順に読み、後のものほど優先されます。最後に `--set` が上書きします。

## ディレクトリ

```
config/          設定（YAML）
scripts/sim.sh   MuJoCo シミュレーターの起動（キャッシュをプロジェクト内に置く）
src/reachy_music/
  app.py           CLI とメインループ（音声・推論・50 Hz 制御のスレッド）
  audio_sources.py 音源（ファイル / Mac のマイク / ロボットのマイク）
  audio_timing.py  ロボットのマイクで欠けた音声を、時刻を見て無音で埋める（受信バッファが小さいとき用）
  beat_tracker.py  窓推論と拍の格子の当てはめ
  beat_backends/   beat_this（AI）
  pll.py           拍の時計と先読み
  moves.py         振付の技（首・アンテナ・体）
  choreography.py  技の合成・曲ごとの切り替え・安全リミッタ
  robot_bridge.py  Reachy Mini SDK との接続（dry / sim / real）
  recorder.py      CSV ログ
  synth.py         デモ曲の合成
tests/           pytest
tools/           計測・評価・分析のツール
```

## テスト

```bash
uv run pytest
```

PLL の収束、全スタイルの振付が安全範囲に収まること、曲の切り替えの判定、拍の推定（合成曲）、座標系と運動学の性質などを確かめます。

## Mac を汚さないために

- Python のパッケージとキャッシュは、すべてプロジェクトの中（`.venv/`、`.uv-cache/`、`.cache/`）に置きます。グローバルには何もインストールしません。
- `scripts/sim.sh` は、シミュレーターの設定ファイルもプロジェクト内（`.cache/home`）に書きます。
- ログ・録音・音源（`logs/`、`media/`）は git の管理外です。

## 参考・使用したもの

- beat_this: F. Foscarin, J. Schlüter, G. Widmer, "Beat this! Accurate beat tracking without DBN postprocessing," ISMIR 2024. （MIT License）
- Reachy Mini SDK と MuJoCo モデル（Pollen Robotics）
- MuJoCo、PyTorch、NumPy、Matplotlib
- 開発には Claude Code（AI によるコーディング支援）を使いました。

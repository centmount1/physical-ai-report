#!/usr/bin/env bash
# Reachy Mini の MuJoCo シミュレーター（デーモン）を、プロジェクト内に閉じ込めて起動する。
#
#   scripts/sim.sh            # 画面なし（headless）
#   scripts/sim.sh viewer     # MuJoCo のビューアを表示（macOS では mjpython が必要）
#
# - HOME をプロジェクト内の .cache/home に向け、デーモンの設定ファイルを Mac のホームに書かない
# - 匿名テレメトリを無効にする（DO_NOT_TRACK / REACHY_MINI_TELEMETRY）
# 停止は Ctrl-C。
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PY="$ROOT/.venv/bin/python"
MJPY="$ROOT/.venv/bin/mjpython"
if [[ ! -x "$PY" ]]; then
  echo "先に 'uv sync' を実行してください" >&2
  exit 1
fi

export HOME="$ROOT/.cache/home"
export HF_HOME="$ROOT/.cache/huggingface"
export TORCH_HOME="$ROOT/.cache/torch"
export MPLCONFIGDIR="$ROOT/.cache/matplotlib"
export DO_NOT_TRACK=1
export REACHY_MINI_TELEMETRY=0
mkdir -p "$HOME"

ARGS=(-m reachy_mini.daemon.app.main --sim --no-media --no-nfc
      --no-preload-datasets --dataset-update-interval 0 --log-level INFO)

if [[ "${1:-headless}" == "viewer" ]]; then
  exec "$MJPY" "${ARGS[@]}"
else
  exec "$PY" "${ARGS[@]}" --headless
fi

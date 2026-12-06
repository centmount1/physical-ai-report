"""レポート用の図の共通スタイル（白地・印刷向け）。

色は役割で決める: 系列は CATEGORICAL を先頭から順に使い（入れ替えない）、文字は INK / INK2 だけを使う。
CATEGORICAL の先頭4色は色覚多様性の検証を通した並び。橙・水色・黄は白地とのコントラストが低いので、
凡例に加えて線の端などに直接ラベルを付ける。
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".cache" / "matplotlib"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

CATEGORICAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"  # 主な文字
INK2 = "#666666"  # 目盛り・凡例・補足
GRID = "#e7e7e7"  # 目盛り線（細い実線）
AXIS = "#c2c2c2"  # 軸
NEUTRAL = "#efefef"  # 発散カラーマップの中央
DIVERGING = LinearSegmentedColormap.from_list("blue_gray_red", ["#1b64be", NEUTRAL, "#dc3c3d"])

JP_FONTS = ["Hiragino Sans", "Hiragino Kaku Gothic ProN", "Noto Sans CJK JP", "IPAexGothic", "Yu Gothic",
            "DejaVu Sans"]


def setup() -> None:
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": JP_FONTS,
        "font.size": 9,
        "axes.unicode_minus": False,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.8,
        "axes.labelcolor": INK2,
        "axes.titlecolor": INK,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.labelcolor": INK2,
        "lines.linewidth": 1.6,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    })


def save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    try:
        shown = path.relative_to(ROOT)
    except ValueError:
        shown = path
    print(f"  図: {shown}")

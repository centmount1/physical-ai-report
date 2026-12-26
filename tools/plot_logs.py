"""実行ログ（logs/<日時>/）から、レポート用の図を作る。

    uv run python tools/plot_logs.py --run logs/<日時> --truth media/songs/medley_demo.beats.csv \\
        --offline logs/eval/medley_demo.csv --sync-run logs/<日時>

1. テンポの追従: 正解の BPM、合成曲での推定（tools/eval_offline.py の結果）、実機で踊りながらの推定、技の切り替え
2. 拍との同期: 拍の時計（PLL）に対して、頭の上下（z）とうなずき（pitch）が拍からどれだけずれているか。
   指令は遅れを見込んで先に出し（先読み）、実測の頭が拍ちょうどに来ているかを、拍の周期の成分の位相で測る。
   マイクで聴いた回（reachy-music --play）は、曲が鳴り始めた時刻（playback.json）がわかるので、
   --truth を渡すと「本当の拍」に対するずれも測る（入力の遅れの補正が合っているかがわかる）。
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import _figstyle as fs  # noqa: E402

PART_NAMES = {1: "ポップ 96", 2: "ハウス 128", 3: "ワルツ 108（3拍子）", 4: "速いポップ 150"}


def read_csv(path: Path) -> tuple[dict[str, np.ndarray], list[dict[str, str]]]:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    cols = {}
    for k in rows[0]:
        try:
            cols[k] = np.array([float(r[k]) if r[k] not in ("", "nan") else np.nan for r in rows])
        except ValueError:
            pass
    return cols, rows


def playback_offset(run: Path) -> float:
    """Log time minus song-file time, for runs that played the song while listening with a mic (--play)."""
    path = run / "playback.json"
    if not path.exists():
        return 0.0  # 曲ファイルを解析した回は、曲の先頭がほぼログの 0 秒
    pb = json.loads(path.read_text())
    return float(pb["t_start_s"]) - float(pb.get("file_start_s", 0.0))


def style_switches(run: Path) -> list[tuple[float, str]]:
    _, rows = read_csv(run / "motion.csv")
    out, prev = [], ""
    for r in rows:
        s = r.get("style", "")
        if s and s != prev:
            out.append((float(r["t"]), s))
            prev = s
    return out


# ============================================================================ テンポの追従
def fig_tempo(truth: Path, offline: Path | None, run: Path | None, out: Path) -> dict:
    import matplotlib.pyplot as plt

    tr, rows = read_csv(truth)
    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    t_end = tr["t_s"][-1] + 2.0
    ax.step(np.append(tr["t_s"], t_end), np.append(tr["bpm"], tr["bpm"][-1]), where="post", color=fs.INK, lw=1.2,
            label="正解")
    summary: dict = {}
    if offline is not None:
        ev, _ = read_csv(offline)
        ax.plot(ev["t_s"], ev["est_bpm"], color=fs.CATEGORICAL[0], label="推定（曲ファイルで評価）")
        ok = np.isfinite(ev["est_bpm"])
        summary["offline_within_5bpm"] = float(np.mean(np.abs(ev["est_bpm"][ok] - ev["true_bpm"][ok]) <= 5))
    if run is not None:
        es, _ = read_csv(run / "estimates.csv")
        off = playback_offset(run)
        ax.plot(es["t"] - off, es["bpm"], color=fs.CATEGORICAL[1], label="推定（実機で踊りながら）")
        es_t0 = float(es["t"][0])
        sw = [(t - off, s) for t, s in style_switches(run) if t >= es_t0]  # 最初の推定より前は既定の技（未選択）
        summary["style_switches"] = [{"t": t, "style": s} for t, s in sw]
        for i, (t, s) in enumerate(sw):
            ax.scatter([t], [163], marker="v", s=36, color=fs.INK2, zorder=3,
                       label="技の切り替え" if i == 0 else None)
            ax.text(t + 0.8, 163, s, fontsize=6.5, color=fs.INK2, va="center")
    part = tr["part"].astype(int)
    for p in sorted(set(part.tolist())):
        tt = tr["t_s"][part == p]
        ax.text(tt.mean(), 84, PART_NAMES.get(p, f"{p}曲目"), ha="center", fontsize=7.5, color=fs.INK2)
    ax.set_xlim(0, t_end)
    ax.set_ylim(80, 170)
    ax.set_xlabel("時間 [秒]")
    ax.set_ylabel("BPM")
    ax.set_title("4曲メドレーでのテンポの追従と、曲ごとの技の切り替え")
    fig.legend(*ax.get_legend_handles_labels(), loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.06))
    fs.save(fig, out)
    return summary


# ============================================================================ 拍との同期
def segments(d: dict[str, np.ndarray], min_s: float = 6.0) -> list[tuple[int, int]]:
    """推定テンポが一定で信頼度が高い区間（切り替え直後の1秒を除く）。"""
    t, bpm = d["t"], np.round(d["bpm"] / 2) * 2
    edges = [0] + [i for i in range(1, len(t)) if abs(bpm[i] - bpm[i - 1]) > 3] + [len(t)]
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        a = int(np.searchsorted(t, t[a] + 1.0))
        k = np.arange(a, b)
        k = k[d["confidence"][k] > 0.5]
        if len(k) and t[k[-1]] - t[k[0]] >= min_s:
            out.append((int(k[0]), int(k[-1]) + 1))
    return out


def lock_to_beats(beats: np.ndarray, v: np.ndarray, period: float, peak_down: bool) -> tuple[float, float]:
    """v の、拍の周期の成分の山（peak_down なら谷）が拍からどれだけずれているか [ms]（負 = 拍より前）と振幅。

    beats は各サンプルの時刻での「拍の番号 + 拍の中の位置」（整数のところが拍）。"""
    ok = np.isfinite(v) & np.isfinite(beats)
    x = v[ok] - v[ok].mean()
    if peak_down:
        x = -x
    z = np.sum(x * np.exp(-2j * np.pi * beats[ok]))
    return float(-np.angle(z) / (2 * np.pi) * period * 1000), float(2 * abs(z) / ok.sum())


def beat_timing(d: dict[str, np.ndarray], a: int, b: int, col: str, peak_down: bool) -> tuple[float, float]:
    """拍の時計（PLL）の拍に対するずれ。"""
    beats = d["beat_index"][a:b] + d["phase"][a:b]
    return lock_to_beats(beats, d[col][a:b], 60.0 / np.nanmedian(d["bpm"][a:b]), peak_down)


def sync_table(run: Path, truth: Path | None = None) -> list[dict]:
    d, _ = read_csv(run / "motion.csv")
    true_beats = None
    if truth is not None and (run / "playback.json").exists():
        tr, _ = read_csv(truth)
        # ログの各時刻での、本当の拍の番号（曲が鳴り始めた時刻で合わせる）
        true_beats = np.interp(d["t"] - playback_offset(run), tr["t_s"], np.arange(len(tr["t_s"])),
                               left=np.nan, right=np.nan)
    rows = []
    for a, b in segments(d):
        r = {"t0": float(d["t"][a]), "t1": float(d["t"][b - 1]), "bpm": float(np.nanmedian(d["bpm"][a:b]))}
        for axis, col, down in (("z", "z_mm", True), ("pitch", "pitch_deg", False)):
            for src in ("cmd", "meas"):
                r[f"{src}_{axis}_ms"], r[f"{src}_{axis}_amp"] = beat_timing(d, a, b, f"{src}_{col}", down)
                if true_beats is not None:
                    r[f"true_{src}_{axis}_ms"], _ = lock_to_beats(true_beats[a:b], d[f"{src}_{col}"][a:b],
                                                                  60.0 / r["bpm"], down)
        rows.append(r)
    return rows


NOD_MIN_AMP = 1.0  # [deg] うなずきの拍の周期の成分がこれ以上ある区間だけ、うなずきの時刻を数える（首を回す技などは除く）


def fig_sync(run: Path, table: list[dict], lead_s: float, out: Path, truth: Path | None = None) -> None:
    """左: 区間の途中の 3 秒の頭の上下、右: テンポごとの、頭が一番下がる時刻と拍のずれ。

    曲が鳴り始めた時刻（playback.json）と正解の拍があれば、拍は正解の拍、ずれも正解の拍に対して描く
    （うなずきも描く）。なければ、拍の時計（PLL）の拍に対して描く。"""
    import matplotlib.pyplot as plt

    d, _ = read_csv(run / "motion.csv")
    use_true = truth is not None and all("true_meas_z_ms" in r for r in table)
    fig, (ax_t, ax_d) = plt.subplots(1, 2, figsize=(7.2, 3.2), gridspec_kw={"width_ratios": [1.6, 1]})
    # 左: 区間の途中の 3 秒
    seg = table[min(1, len(table) - 1)]
    t0 = seg["t0"] + 4.0
    k = (d["t"] >= t0) & (d["t"] <= t0 + 3.0)
    km = k & np.isfinite(d["meas_z_mm"])
    if use_true:
        tr, _ = read_csv(truth)
        beat_t = tr["t_s"] + playback_offset(run)  # 正解の拍を、ログの時刻で
        beat_t = beat_t[(beat_t >= t0) & (beat_t <= t0 + 3.0)]
    else:
        beat_idx = d["beat_index"][k]
        beat_t = d["t"][k][1:][np.diff(beat_idx) > 0]
    for i, bt in enumerate(beat_t):
        ax_t.axvline(bt - t0, color=fs.AXIS, lw=1.0, label=("拍（正解）" if use_true else "拍") if i == 0 else None,
                     zorder=0)
    cmd, meas = d["cmd_z_mm"][k], d["meas_z_mm"][km]
    ax_t.plot(d["t"][k] - t0, cmd - cmd.mean(), color=fs.CATEGORICAL[0], label="指令")
    ax_t.plot(d["t"][km] - t0, meas - meas.mean(), color=fs.CATEGORICAL[1], marker="o", ms=3.5,
              label="実測 上下 z（10 Hz で記録）" if use_true else "実測（10 Hz で記録）")
    ax_t.set_xlabel("時間 [秒]")
    ax_t.set_ylabel("頭の高さ z（平均からの差）[mm]")
    ax_t.set_title(f"頭の上下（{seg['bpm']:.0f} BPM の3秒間）")
    ax_t.grid(axis="x", visible=False)
    # 右: テンポごとのずれ（点の色と形は左と同じ: 青 = 指令、橙の丸 = 実測の上下、橙の三角 = 実測のうなずき）
    pre = "true_" if use_true else ""
    bpm = [r["bpm"] for r in table]
    ax_d.axhline(0, color=fs.INK2, lw=1.0)
    ax_d.axhline(-lead_s * 1000, color=fs.AXIS, lw=1.0)
    ax_d.text(min(bpm) - 6, -lead_s * 1000 + 6, f"指令は {lead_s:.2f} 秒早く出す", fontsize=7, color=fs.INK2,
              va="bottom")
    ax_d.text(min(bpm) - 6, 6, "拍ちょうど", fontsize=7, color=fs.INK2, va="bottom")
    ax_d.scatter(bpm, [r[f"{pre}cmd_z_ms"] for r in table], s=34, color=fs.CATEGORICAL[0], edgecolors="white",
                 zorder=3)
    ax_d.scatter(bpm, [r[f"{pre}meas_z_ms"] for r in table], s=34, color=fs.CATEGORICAL[1], edgecolors="white",
                 zorder=3)
    if use_true:
        nods = [(r["bpm"], r["true_meas_pitch_ms"]) for r in table if r["meas_pitch_amp"] >= NOD_MIN_AMP]
        if nods:
            ax_d.scatter(*zip(*nods), s=40, marker="^", color=fs.CATEGORICAL[1], edgecolors="white", zorder=3,
                         label="実測 うなずき pitch")
    ax_d.set_xlabel("BPM")
    ax_d.set_ylabel("正解の拍とのずれ [ms]" if use_true else "拍とのずれ [ms]")
    ax_d.set_ylim(-260 if lead_s > 0.18 else -200, 60)
    ax_d.set_xlim(min(bpm) - 8, max(bpm) + 8)
    ax_d.set_title("頭が一番下がる時刻（負 = 拍より前）")
    handles, labels = ax_t.get_legend_handles_labels()
    h2, l2 = ax_d.get_legend_handles_labels()
    fig.legend(handles + h2, labels + l2, loc="lower center", ncol=len(labels + l2), bbox_to_anchor=(0.5, -0.07))
    fig.tight_layout()
    fs.save(fig, out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, help="実機のダンスのログ（テンポの追従と技の切り替え）")
    ap.add_argument("--truth", type=Path, help="曲の拍の正解（<曲>.beats.csv）")
    ap.add_argument("--offline", type=Path, help="tools/eval_offline.py の結果（logs/eval/<曲>.csv）")
    ap.add_argument("--sync-run", type=Path, help="同期を調べるログ（既定は --run）")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "logs" / "figures")
    args = ap.parse_args()
    fs.setup()
    summary: dict = {}
    if args.truth:
        summary["tempo"] = fig_tempo(args.truth, args.offline, args.run, args.out_dir / "fig_tempo.png")
    sync_run = args.sync_run or args.run
    if sync_run:
        table = summary["sync"] = sync_table(sync_run, args.truth)
        lead = json.loads((sync_run / "config.json").read_text())["sync"]["lead_s"]
        print(f"拍とのずれ（{sync_run.name}、負 = 拍より前、先読み {lead:.2f} 秒）")
        for r in table:
            print(f"  {r['t0']:5.1f}–{r['t1']:5.1f} 秒 {r['bpm']:5.1f} BPM: 上下 z 指令 {r['cmd_z_ms']:+5.0f} ms → 実測 "
                  f"{r['meas_z_ms']:+4.0f} ms、うなずき pitch 指令 {r['cmd_pitch_ms']:+5.0f} ms → 実測 {r['meas_pitch_ms']:+4.0f} ms")
            if "true_meas_z_ms" in r:
                print(f"      本当の拍に対して: 上下 z 実測 {r['true_meas_z_ms']:+4.0f} ms、"
                      f"うなずき pitch 実測 {r['true_meas_pitch_ms']:+4.0f} ms")
        fig_sync(sync_run, table, lead, args.out_dir / "fig_sync.png", args.truth)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "logs_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

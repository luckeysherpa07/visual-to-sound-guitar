"""Live view of V2N training runs (env guitar2midi): validation metrics from <run>/eval_metrics.jsonl.

    python scripts/35e_watch_v2n_runs.py                          # today's cp17 runs, table + plot once
    python scripts/35e_watch_v2n_runs.py --every 60               # refresh every 60 s (Ctrl+C to stop)
    python scripts/35e_watch_v2n_runs.py --runs 2026-12-03_cp17_v2n_D_sel 2026-11-30_cp17_v2n_D

Prints per run the last validation points and the best one, and writes outputs/runs/cp17_live.png (val note F1,
frame F1, val loss vs step; open it in VS Code, it reloads when the file changes). The values are V2N's own
training-time evaluation (mean over val records, onset threshold of the run: 0.5 for A / D, 0.1 for the
regularised D runs), so they are comparable between runs with the same threshold, not with the pooled 35d numbers.
"""

import argparse
import datetime
import json
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path("outputs/runs")
KEYS = [("eval_note/f1", "val note F1@50 (%)", 100), ("eval_frame/f1", "val frame F1 (%)", 100),
        ("eval_loss", "val loss", 1)]


def load(run: Path) -> list[dict]:
    f = run / "eval_metrics.jsonl"
    return [json.loads(line) for line in f.read_text().splitlines() if line.strip()] if f.exists() else []


def threshold(run: Path) -> str:
    try:
        t = json.loads((run / "run_info.json").read_text()).get("select_threshold")
    except FileNotFoundError:
        return "?"
    return "0.5" if t is None else f"{t:g}"


def show(runs: list[Path], out: Path, last: int) -> None:
    print(f"\n=== {datetime.datetime.now():%H:%M:%S} ===")
    fig, axes = plt.subplots(1, len(KEYS), figsize=(5 * len(KEYS), 3.8))
    for run in runs:
        rows = load(run)
        if not rows:
            print(f"{run.name}: no validation yet")
            continue
        best = max(rows, key=lambda r: r["eval_note/f1"])
        print(f"{run.name}  (threshold {threshold(run)}; best note F1 {100 * best['eval_note/f1']:.2f} % "
              f"at step {best['step']})")
        for r in rows[-last:]:
            print(f"   step {r['step']:6d}  note F1 {100 * r['eval_note/f1']:5.1f} %  "
                  f"P {100 * r.get('eval_note/precision', 0):5.1f}  R {100 * r.get('eval_note/recall', 0):5.1f}  "
                  f"frame F1 {100 * r.get('eval_frame/f1', 0):5.1f} %  val loss {r.get('eval_loss', float('nan')):.4f}")
        steps = [r["step"] for r in rows]
        label = f"{run.name.split('_cp17_v2n_')[-1]} (thr {threshold(run)})"
        for ax, (k, _, scale) in zip(axes, KEYS):
            ax.plot(steps, [scale * r.get(k, float("nan")) for r in rows], "-o", ms=2, label=label)
    for ax, (_, name, _) in zip(axes, KEYS):
        ax.set_xlabel("step")
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"CP17 V2N runs, validation every 500 steps (updated {datetime.datetime.now():%H:%M})", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=100)
    plt.close(fig)
    print(f"plot: {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--runs", nargs="+", help="run folder names in outputs/runs (default: today's cp17 runs)")
    p.add_argument("--every", type=int, default=0, help="refresh every N seconds (0 = once)")
    p.add_argument("--last", type=int, default=4, help="validation points printed per run")
    p.add_argument("--out", type=Path, default=RUNS / "cp17_live.png")
    args = p.parse_args()
    while True:
        names = args.runs or sorted(r.name for r in RUNS.glob(f"{datetime.date.today()}_cp17_v2n_*"))
        show([RUNS / n for n in names], args.out, args.last)
        if not args.every:
            break
        time.sleep(args.every)


if __name__ == "__main__":
    main()

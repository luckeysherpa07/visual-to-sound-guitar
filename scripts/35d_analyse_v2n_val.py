"""CP17 17d: what does a trained V2N run get right on the validation records — timing, pitch, or neither?

    python scripts/35d_analyse_v2n_val.py --run outputs/runs/2026-11-30_cp17_v2n_D            # env v2n

Runs the run's best.safetensors on every validation record (strips from the run's data_dir, as in training) and
reports, pooled over records:
  - note P/R/F1 (onset 50 ms, pitch) and pitch-agnostic timing P/R/F1, each vs a control = the prediction of
    another validation record (same length cut) scored against this record's labels;
  - threshold-free timing: correlation of the summed onset probability with the label onset curve at lags -4..4
    frames (own vs other record);
  - pitch errors of timing-matched onsets (exact / octave / +-1-2 semitones / other);
  - frame-level pitch ranking: mean rank of the sounding label pitches in the frame probabilities vs ranking by
    training pitch frequency (prior);
  - predicted vs label pitch histograms;
  - onset-threshold sweep (--sweep): note / timing P/R/F1 when the cached probabilities are decoded with V2N's
    NoteDecoder at lower onset thresholds (frame threshold 0.5; it made no difference). The threshold is chosen
    here, on val, and then fixed for the test sets (17e).
Writes <run>/val_analysis/{probs/<record>.npz, summary.txt, threshold_sweep.csv, pitch_hist.png,
rolls/<record>.png (6 records)}.
"""

import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np

from guitar2midi.evaluation import note_metrics as M

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed" / "v2n_guitar"
FPS = 25
MIN_MIDI = 21


def load_strips(h5: Path, record: str) -> np.ndarray:
    import cv2

    with h5py.File(h5) as f:
        return np.stack([cv2.imdecode(b, cv2.IMREAD_GRAYSCALE) for b in f[record]["frames"][:]])


def label_notes(record: str) -> np.ndarray:
    """(onset, offset, pitch) of notes whose onset lies in the record; notes that started before it (negative
    onset in the TSV, kept there for the frame label) have no onset here and are dropped."""
    d = np.loadtxt(DATA / "TSV" / f"{record}.tsv", skiprows=1, ndmin=2)
    d = d[d[:, 0] >= 0] if len(d) else d
    return d[:, [0, 1, 3]] if len(d) else np.zeros((0, 3))


def onset_curve_labels(notes: np.ndarray, n: int) -> np.ndarray:
    c = np.zeros(n)
    for on in notes[:, 0]:
        k = int(round(on * FPS))
        if 0 <= k < n:
            c[k] += 1
    return c


def lag_corr(a: np.ndarray, b: np.ndarray, lags=range(-4, 5)) -> np.ndarray:
    out = []
    for lag in lags:
        x, y = (a[lag:], b[:len(b) - lag]) if lag >= 0 else (a[:lag], b[-lag:])
        out.append(np.corrcoef(x, y)[0, 1] if x.std() > 0 and y.std() > 0 else 0.0)
    return np.array(out)


def pooled(ref_list, est_list, fn, durations):
    """Records placed one after another on one timeline (10 s gap, longer than any tolerance), scored in one
    call: exact pooled P/R/F (also for timing F1, whose onset merging makes per-record counts not additive)."""
    refs, ests, t0 = [], [], 0.0
    for ref, est, dur in zip(ref_list, est_list, durations):
        if len(ref):
            refs.append(ref + [t0, t0, 0])
        if len(est):
            ests.append(est + [t0, t0, 0])
        t0 += dur + 10.0
    cat = lambda xs: np.concatenate(xs) if xs else np.zeros((0, 3))
    return fn(cat(refs), cat(ests))


def threshold_sweep(P, ref, names, nfr, thresholds, frame_threshold=0.5):
    import sys

    import torch

    from guitar2midi.baselines.v2n import V2N_REPO
    sys.path.insert(0, str(V2N_REPO))
    from model.decoding import NoteDecoder

    durs = [nfr[n] / FPS for n in names]
    rows = []
    for ot in thresholds:
        dec = NoteDecoder(onset_threshold=ot, frame_threshold=frame_threshold, fps=FPS,
                          prefer_onset_predictions=True, prefer_offset_predictions=False)
        est = {}
        for n in names:
            o = dec({"onset_probs": torch.from_numpy(P[n]["onset"].astype(np.float32)),
                     "frame_probs": torch.from_numpy(P[n]["frame"].astype(np.float32))})
            est[n] = (np.column_stack([o.intervals.astype(float) / FPS, o.pitches + MIN_MIDI])
                      if len(o) else np.zeros((0, 3)))
        refs, ests = [ref[n] for n in names], [est[n] for n in names]
        nt = pooled(refs, ests, lambda a, b: M.note_prf(a, b)[:3], durs)
        tm = pooled(refs, ests, lambda a, b: M.timing_prf(a, b)[:3], durs)
        rows.append({"onset_threshold": ot, "n_pred": sum(len(v) for v in ests),
                     "note_p": nt[0], "note_r": nt[1], "note_f": nt[2],
                     "timing_p": tm[0], "timing_r": tm[1], "timing_f": tm[2]})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--rolls", type=int, default=6)
    p.add_argument("--sweep", type=float, nargs="*", default=[0.5, 0.3, 0.2, 0.15, 0.1, 0.07, 0.05],
                   help="onset thresholds to decode the cached probabilities with")
    args = p.parse_args()
    run = args.run.resolve()
    out = run / "val_analysis"
    (out / "probs").mkdir(parents=True, exist_ok=True)

    import yaml
    data_dir = Path(yaml.safe_load((run / "config.yaml").read_text())["data_dir"])
    recs = [r for r in csv.DictReader(open(DATA / "records.csv")) if r["split"] == "valid"]
    train = [r for r in csv.DictReader(open(DATA / "records.csv")) if r["split"] == "train"]

    # ---- inference (cached)
    todo = [r for r in recs if not (out / "probs" / f"{r['record']}.npz").exists()]
    if todo:
        from guitar2midi.baselines.v2n import V2NTranscriber
        tr = V2NTranscriber(checkpoint=run / "best.safetensors", model_config=run / "config.yaml", batch_size=2)
        for i, r in enumerate(todo):
            strips = load_strips(data_dir / "pieces" / f"{r['piece']}.h5", r["record"])
            pr = tr.probs(strips)
            notes = tr.decode(pr)
            np.savez_compressed(out / "probs" / f"{r['record']}.npz", onset=pr["onset_probs"].astype(np.float16),
                                frame=pr["frame_probs"].astype(np.float16),
                                notes=np.array([(a, b, q) for a, b, q, _ in notes]).reshape(-1, 3))
            print(f"[{i + 1}/{len(todo)}] {r['record']}: {len(notes)} notes", flush=True)

    # ---- analysis
    names = [r["record"] for r in recs]
    P = {n: np.load(out / "probs" / f"{n}.npz") for n in names}
    ref = {n: label_notes(n) for n in names}
    est = {n: P[n]["notes"].astype(float) for n in names}
    nfr = {n: len(P[n]["onset"]) for n in names}
    rng = np.random.default_rng(0)
    other = {n: names[(i + 1 + rng.integers(len(names) - 1)) % len(names)] for i, n in enumerate(names)}

    def cut(notes, n):  # another record's prediction, restricted to this record's length
        return notes[notes[:, 0] < n / FPS] if len(notes) else notes

    lines = [f"run {run.name}, {len(names)} val records, {sum(nfr.values()) / FPS / 3600:.2f} h, "
             f"{sum(len(v) for v in ref.values())} label notes, {sum(len(v) for v in est.values())} predicted"]
    note = lambda a, b: M.note_prf(a, b)[:3]
    timing = lambda a, b: M.timing_prf(a, b)[:3]
    for label, fn in (("note F1@50 (pitch)", note), ("timing F1@50 (no pitch)", timing)):
        own = pooled([ref[n] for n in names], [est[n] for n in names], fn, [nfr[n] / FPS for n in names])
        ctl = pooled([ref[n] for n in names], [cut(est[other[n]], nfr[n]) for n in names], fn,
                     [nfr[n] / FPS for n in names])
        lines.append(f"{label}: own P {own[0]:.3f} R {own[1]:.3f} F {own[2]:.3f} | other record "
                     f"P {ctl[0]:.3f} R {ctl[1]:.3f} F {ctl[2]:.3f}")

    # threshold-free timing: summed onset prob vs label onset curve
    lags = list(range(-4, 5))
    c_own = np.zeros(len(lags))
    c_ctl = np.zeros(len(lags))
    for n in names:
        g = M.onset_curve(ref[n], nfr[n] / FPS) if len(ref[n]) else np.zeros(nfr[n])
        s = P[n]["onset"].astype(float).sum(1)
        so = P[other[n]]["onset"].astype(float).sum(1)
        m = min(len(g), len(s), len(so))
        c_own += lag_corr(s[:m], g[:m], lags)
        c_ctl += lag_corr(so[:m], g[:m], lags)
    c_own /= len(names)
    c_ctl /= len(names)
    lines.append("onset-prob vs label onsets, mean corr by lag (frames; + = prediction later): "
                 + " ".join(f"{l}:{v:.3f}" for l, v in zip(lags, c_own)))
    lines.append("  control (other record's onset prob): "
                 + " ".join(f"{l}:{v:.3f}" for l, v in zip(lags, c_ctl)))

    # pitch errors of timing-matched onsets (greedy nearest within 50 ms)
    diffs = []
    for n in names:
        r_, e_ = ref[n], est[n]
        if not len(r_) or not len(e_):
            continue
        used = set()
        for on, _, q in e_:
            d = np.abs(r_[:, 0] - on)
            cand = [j for j in np.argsort(d) if d[j] <= 0.05 and j not in used]
            if not cand:
                continue
            # prefer a pitch-exact match among the time matches
            j = next((j for j in cand if r_[j, 2] == q), cand[0])
            used.add(j)
            diffs.append(int(q - r_[j, 2]))
    diffs = np.array(diffs)
    if len(diffs):
        ad = np.abs(diffs)
        lines.append(f"timing-matched predicted onsets: {len(diffs)}; pitch exact {np.mean(ad == 0):.1%}, "
                     f"octave {np.mean((ad == 12) | (ad == 24)):.1%}, +-1-2 st {np.mean((ad >= 1) & (ad <= 2)):.1%}, "
                     f"same pitch class (not exact) {np.mean((ad % 12 == 0) & (ad > 0)):.1%}, "
                     f"other {np.mean((ad > 2) & (ad % 12 != 0)):.1%}")

    # frame-level pitch ranking at sounding label pitches
    prior = np.zeros(88)
    for r in train:
        for on, off, q in label_notes(r["record"]):
            k = int(q) - MIN_MIDI
            if 0 <= k < 88:
                prior[k] += max(off - on, 0)
    prior_rank = np.empty(88)
    prior_rank[np.argsort(-prior)] = np.arange(1, 89)
    ranks, pranks, top1, ptop1, nfr_lab = [], [], 0, 0, 0
    for n in names:
        fr = P[n]["frame"].astype(float)
        lab = np.zeros_like(fr, bool)
        for on, off, q in ref[n]:
            k = int(q) - MIN_MIDI
            if 0 <= k < 88:
                lab[max(0, int(round(on * FPS))):max(0, int(round(off * FPS))), k] = True
        for t in np.flatnonzero(lab.any(1)):
            order = np.empty(88)
            order[np.argsort(-fr[t])] = np.arange(1, 89)
            ks = np.flatnonzero(lab[t])
            ranks += list(order[ks])
            pranks += list(prior_rank[ks])
            top1 += lab[t, np.argmax(fr[t])]
            ptop1 += lab[t, np.argmax(prior)]
            nfr_lab += 1
    lines.append(f"frames with a sounding label note: {nfr_lab}; mean rank of label pitches (1 = top of 88): "
                 f"model {np.mean(ranks):.1f} (median {np.median(ranks):.0f}), prior {np.mean(pranks):.1f} "
                 f"(median {np.median(pranks):.0f}); top-1 pitch sounding: model {top1 / nfr_lab:.1%}, "
                 f"prior {ptop1 / nfr_lab:.1%}")

    # pitch histograms
    allest = np.concatenate([est[n][:, 2] for n in names if len(est[n])]) if any(len(v) for v in est.values()) \
        else np.zeros(0)
    allref = np.concatenate([ref[n][:, 2] for n in names if len(ref[n])])
    if len(allest):
        u, c = np.unique(allest.astype(int), return_counts=True)
        top = sorted(zip(c, u), reverse=True)[:8]
        lines.append(f"predicted pitches: {len(u)} distinct, top 8 " + ", ".join(f"{q}:{k}" for k, q in top)
                     + f"; label pitches: {len(np.unique(allref))} distinct")
    # onset-threshold sweep on the cached probabilities
    if args.sweep:
        sweep = threshold_sweep(P, ref, names, nfr, args.sweep)
        with open(out / "threshold_sweep.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep[0]))
            w.writeheader()
            w.writerows(sweep)
        lines.append("onset-threshold sweep (frame threshold 0.5):")
        lines += [f"  {r['onset_threshold']}: {r['n_pred']} notes, note P {r['note_p']:.3f} R {r['note_r']:.3f} "
                  f"F {r['note_f']:.3f}, timing F {r['timing_f']:.3f}" for r in sweep]

    per_rec = {n: (len(ref[n]), len(est[n]), round(M.note_prf(ref[n], est[n])[2], 3)) for n in names}
    (out / "per_record.json").write_text(json.dumps(per_rec, indent=1))
    (out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 3))
    bins = np.arange(35.5, 90.5)
    ax.hist(allref, bins, alpha=0.6, density=True, label="label")
    if len(allest):
        ax.hist(allest, bins, alpha=0.6, density=True, label="predicted")
    ax.set_xlabel("MIDI pitch")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "pitch_hist.png", dpi=110)
    plt.close(fig)

    # piano rolls of the records with most label notes
    (out / "rolls").mkdir(exist_ok=True)
    for n in sorted(names, key=lambda n: -len(ref[n]))[:args.rolls]:
        fr = P[n]["frame"].astype(float)
        T = min(len(fr), 30 * FPS)
        fig, ax = plt.subplots(2, 1, figsize=(12, 5), sharex=True)
        ax[0].imshow(fr[:T, 15:70].T, origin="lower", aspect="auto", cmap="magma", vmin=0, vmax=1,
                     extent=[0, T / FPS, 36, 91])
        for on, off, q in ref[n]:
            if on < T / FPS:
                ax[0].plot([on, min(off, T / FPS)], [q, q], "c-", lw=1)
        ax[0].set_title(f"{n}: frame prob (cyan = label notes)")
        ax[1].plot(np.arange(T) / FPS, P[n]["onset"][:T].astype(float).sum(1), lw=0.8, label="sum onset prob")
        for on in ref[n][:, 0]:
            if on < T / FPS:
                ax[1].axvline(on, color="c", lw=0.4)
        ax[1].set_xlabel("s")
        ax[1].legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(out / "rolls" / f"{n}.png", dpi=90)
        plt.close(fig)


if __name__ == "__main__":
    main()

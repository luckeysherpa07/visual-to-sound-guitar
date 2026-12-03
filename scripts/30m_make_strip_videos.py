"""Check videos of the fretboard strips of the evaluation clips (env guitar2midi).

    python scripts/30m_make_strip_videos.py                       # all three test sets
    python scripts/30m_make_strip_videos.py --sets gaps --clips 019_Vpswc_c1

Per clip with strips: the clip's video with the tracked quads (green = nut -> fret 20, orange = nut -> bridge),
below it the fret strip (strips/, run A input) and the full strip (strips_full/, run D input), frame by frame at
25 fps; frames outside the valid mask (cuts, dissolves) are labelled "NOT SCORED". For looking at what the models
see and for checking the tracking; the models never read these videos.

Input:  data/interim/<clips-dir>/{video/<clip>.mp4, strips/<clip>{.npy,_corners.npy,_valid.npy}, strips_full/<clip>.npy}
Writes: data/interim/<clips-dir>/strips_videos/<clip>.mp4 (H.264) + README.txt (next to strips/ and strips_full/)
"""

import argparse
import subprocess
from pathlib import Path

import numpy as np

from guitar2midi.preprocessing.fretboard_tracking import strip_video_frames
from guitar2midi.preprocessing.video import read_frames

SETS = {"gaps": Path("data/interim/baseline_clips"), "guifir": Path("data/interim/baseline_clips_guifir"),
        "magcil": Path("data/interim/baseline_clips_magcil")}


def write_mp4(frames, dst: Path, fps: float = 25.0) -> int:
    proc = None
    n = 0
    for f in frames:
        if proc is None:
            h, w = f.shape[:2]
            proc = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                     "-s", f"{w}x{h}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-crf", "23",
                                     "-pix_fmt", "yuv420p", str(dst)], stdin=subprocess.PIPE)
        proc.stdin.write(np.ascontiguousarray(f).tobytes())
        n += 1
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {dst}")
    return n


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sets", nargs="+", choices=sorted(SETS), default=list(SETS))
    p.add_argument("--clips", nargs="+", help="only these clip ids")
    args = p.parse_args()

    for name in args.sets:
        d = SETS[name]
        out = d / "strips_videos"
        out.mkdir(parents=True, exist_ok=True)
        ids = sorted(f.name[:-len("_corners.npy")] for f in (d / "strips").glob("*_corners.npy"))
        if args.clips:
            ids = [c for c in ids if c in args.clips]
        for cid in ids:
            frames = read_frames(d / "video" / f"{cid}.mp4")
            corners = np.load(d / "strips" / f"{cid}_corners.npy")
            fret = np.load(d / "strips" / f"{cid}.npy")
            full = np.load(d / "strips_full" / f"{cid}.npy")
            valid = np.load(d / "strips" / f"{cid}_valid.npy")
            n = write_mp4(strip_video_frames(frames, corners, fret, full, valid, title=f"{name} {cid}"),
                          out / f"{cid}.mp4")
            note = "" if len(frames) == len(fret) else f"  (video {len(frames)} frames, strips {len(fret)})"
            print(f"{name} {cid}: {n} frames, {100 * valid[:n].mean():.0f} % scored{note}", flush=True)
        (out / "README.txt").write_text(
            "Check videos of the evaluation-clip strips, made by scripts/30m_make_strip_videos.py.\n"
            "Top: clip video, green = fret strip area (nut -> fret 20), orange = full strip area (nut -> bridge).\n"
            "Middle: fret strip (run A input). Bottom: full strip (run D input). 25 fps, silent.\n"
            "'NOT SCORED' = frame outside the valid mask (cut / dissolve), excluded from every evaluation.\n")


if __name__ == "__main__":
    main()

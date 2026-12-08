# Baseline study — progress log

One section per checkpoint: date, what was run, result, what we learned, where the outputs are.
Plan: [2026-11-23_baseline_study_plan.md](2026-11-23_baseline_study_plan.md). Short status table: `CLAUDE.md` → "Current phase".

**Renumbering (2026-11-24).** The study now also covers GuiFiR-Vid and magcil. New CP7 (GuiFiR preprocessing),
CP8 (magcil preprocessing), CP9 (MMAudio, all datasets), CP10 (V2N, all datasets); the results table is now CP11,
the V2N fine-tune CP12, optional extensions CP13. Later the same day the full-string strips (nut → bridge, picking hand visible) were inserted as CP12, so the fine-tune is CP13 and the extensions CP14. Sections below keep their original names; "CP7 (part 1)" is GAPS
content of today's CP9/CP11. Plan: "Extension" section in the plan file.

**Renumbering (2026-11-25, supervisor meeting).** More baselines and LoRA before the V2N training: CP13 more
video → audio baselines, CP14 video → MIDI baselines, CP15 LoRA fine-tune of MMAudio, CP16 V2N trained on guitar
(was CP13; full fine-tune only, no LoRA), CP17 results table + summary. Old optional CP14 absorbed into CP13/CP14.
Meeting notes: [2026-11-25_supervisor_meeting.md](2026-11-25_supervisor_meeting.md).

**Renumbering (2026-11-26).** The video → MIDI baselines are split: CP14 Audeo zero-shot, CP15 Foley Music
(retrained on its own data). Then CP16 LoRA fine-tune of MMAudio (was CP15), CP17 V2N trained (was CP16), CP18
results table + summary (was CP17). Sections written before keep the numbers of their day.

Note: `data/` and `outputs/` are not in git. Paths below are local; rerun the command to regenerate them.

---

## CP0 — Plan saved (2026-11-23)

- Plan written to `CLAUDE.md` and `docs/notes/2026-11-23_baseline_study_plan.md`. Commit `c598b03`.
- Context: supervisor meeting 2026-11-23. FPE / GuiFiR work paused; first measure how bad existing video→audio / video→MIDI models are on guitar.

---

## CP1 — GAPS data in place (2026-11-23)

**Command**

```bash
python scripts/30a_download_gaps.py --split test
```

**Source:** Hugging Face `xavriley/GAPS` v1.1 (metadata, audio, MIDI) + YouTube via `yt_id` (videos, max 720p, with audio track).
Not the v1 Zenodo zip in `~/Downloads/gaps_v1_no_audio.zip`: its file names clash by case (`bc1wc` / `Bc1wc`) and it has no audio.

**Result**

| | Test split |
|---|---|
| Pieces | 30 (27 performers) |
| MIDI | 30/30 |
| Audio | 30/30, 1.77 h, 1.2 GB |
| Videos | 30/30, none missing, 853 MB |
| Usable (audio + video) | 1.77 h |

Per piece (audio/video length in s):

| id | audio | video | fps | resolution |
|---|---:|---:|---:|---|
| 019_Vpswc | 156.1 | 156.2 | 29.97 | 640x480 |
| 027_Zpswc | 404.9 | 405.0 | 23.976 | 1280x720 |
| 031_vpswc | 186.5 | 186.6 | 25 | 1280x720 |
| 043_bc1wc | 328.0 | 328.1 | 29.97 | 1280x720 |
| 051_rc1wc | 146.1 | 146.1 | 23.976 | 1280x720 |
| 063_bV1wc | 181.5 | 181.5 | 30 | 1280x720 |
| 100_Lf1wc | 222.6 | 222.7 | 25 | 1280x720 |
| 104_xf1wc | 184.4 | 184.5 | 29.97 | 1280x720 |
| 111_hf1wc | 250.3 | 250.4 | 29.97 | 1280x720 |
| 112_mf1wc | 326.7 | 326.7 | 29.97 | 1280x720 |
| 118_VD1wc | 120.7 | 120.8 | 25 | 1280x720 |
| 126_XD1wc | 182.6 | 182.7 | 29.97 | 1280x720 |
| 142_GD1wc | 238.9 | 238.9 | 23.976 | 1280x720 |
| 179_pM1wc | 189.1 | 189.2 | 23.976 | 1280x720 |
| 201_gk1wc | 190.9 | 191.0 | 25 | **320x240** |
| 208_c41wc | 200.2 | 200.3 | 29.97 | 1280x720 |
| 212_y41wc | 322.5 | 322.5 | 25 | 640x480 |
| 222_W41wc | 148.5 | 148.5 | 23.976 | 1280x720 |
| 235_Ny1wc | 415.8 | 415.9 | 30 | 848x480 |
| 247_sy1wc | 131.8 | 131.9 | 29.97 | 1280x720 |
| 263_cw1wc | 296.9 | 296.9 | 25 | 1280x720 |
| 270_Jw1wc | 102.7 | 102.7 | 30 | 1280x720 |
| 291_3Sswc | 134.9 | 135.0 | 29.97 | 1280x720 |
| 294_BSswc | 125.0 | 125.0 | 24 | 1280x720 |
| 303_5N1wc | 154.6 | 154.7 | 30 | 1280x720 |
| 341_1M1wc | 127.4 | 127.5 | 23.976 | 1280x720 |
| 354_-k1wc | 127.1 | 127.2 | 25 | 1280x720 |
| 358_441wc | 134.4 | 134.4 | 29.97 | 640x480 |
| 373_4w1wc | 428.2 | 428.3 | 25 | 1280x720 |
| 375_1w1wc | 207.4 | 207.5 | 25 | 640x360 |

**What we learned**

- All test videos are still on YouTube.
- Audio and video lengths match within 0.1 s for every piece, so GAPS audio is most likely the video's own audio track. Sync is checked properly in CP2.
- Frame rates vary (23.976–30 fps) → resample to 25 fps as in V2N.
- One very low-resolution video (`201_gk1wc`, 320x240); possibly unusable for V2N strips.
- yt-dlp warns that Python 3.10 is deprecated; works for now, a future yt-dlp may need 3.11.

**Outputs (local):** `data/raw/gaps/{audio,midi,videos}/`, `data/raw/gaps/summary_test.csv`, `data/raw/gaps/videos/failed_test.tsv` (empty).

---

## CP2 — Evaluation clips (2026-11-23)

**Command**

```bash
python scripts/30b_make_eval_clips.py
```

**What it does:** for every GAPS test piece, 3 non-overlapping 8 s windows (one per third of the piece, random among
windows with ≥ 8 note onsets, seeded). Per clip: silent video resampled to 25 fps, real GAPS audio, GT MIDI (notes
with onset in the window, shifted to 0, offsets clipped at the window end). Changed from the plan: all 30 pieces
instead of ~20, so pieces without a visible guitar can be removed and enough remain.

**Result**

| | |
|---|---|
| Clips | 90 (30 pieces × 3), 12.0 min |
| Notes per clip | median 31 (range 12–77) |
| Sync correlation | 0.98–1.00 for every clip |
| Sync lag (video audio vs GAPS audio) | constant per piece: 0 ms (2 pieces), 13.1 ms (2), 23.2 ms (1), 36.3 ms (21), 49.4 ms (4) |
| Residual lag after correction | < 0.1 ms on all 90 clips |

**Sync finding.** GAPS audio (and therefore its MIDI) is *earlier* than the picture by a constant amount per piece.
The values are exactly audio-codec priming delays at 44.1 kHz: 576 samples = 13.1 ms (MP3), 1024 = 23.2 ms (AAC),
1600 = 36.3 ms, 2176 = 49.4 ms (sums of these). So the GAPS wav was decoded from a differently encoded copy of the
YouTube audio. Instead of dropping the 4 pieces with > 40 ms (1 frame) lag, as first planned, every clip is corrected:
video window [t, t+8) is paired with GAPS audio/MIDI [t − lag, t − lag + 8). Without this, most GT onsets would be
~1 frame early relative to the video. **This matters for the whole thesis, not only the baseline: any GAPS
video↔MIDI pairing must apply this per-piece lag.**

**Contact sheet** — first version showed only the middle frame per clip; now 3 frames per clip (start, middle,
end; `--frames-per-clip`), which also reveals camera cuts and non-guitar shots inside a clip.

**Clips without a guitar and how they were fixed (goal: keep all 90 clips)**
- First sheet: no guitar in `358_441wc_c1` (album cover), `358_441wc_c3` (landscape), `208_c41wc_c1` (Christmas decoration).
- Step 1, `--reject <clip_id>`: marks the window as bad (`rejected_windows.txt`) and draws a new random window from the
  same part of the piece. Only the rejected clips change. Did not help here: the new windows were again landscapes / a dissolve.
- Step 2, timeline check (one frame every 5 s of the full video): `358_441wc` is a slideshow-style video, the guitarist
  is only visible at ~25–58 s and ~75–92 s; `208_c41wc` is clear at ~30–60 s (dissolves around 20–25 s and 65 s).
- Step 3, `--set <clip_id>=<start>` (`manual_windows.txt`, column `window=manual` in clips.csv):
  `358_441wc_c1=27`, `358_441wc_c2=42`, `358_441wc_c3=77`, `208_c41wc_c1=31`. All frames now show the guitarist.
- Lesson for CP8 (270 train videos): some GAPS videos contain long non-guitar parts, so a per-video visibility check
  is needed there (automatic, e.g. CLIP zero-shot, instead of by eye).

**Other observations**
- Many videos are edited multi-camera productions (cuts between wide shot and close-ups inside a piece, e.g. `100_Lf1wc`, `201_gk1wc`, `291_3Sswc`, `373_4w1wc`). Fine for V2A; for V2N strips (CP5) one homography per clip only works if there is no cut inside the clip.
- `201_gk1wc` is 320×240.
- Camera views range from full body to fretboard close-ups; mostly front-facing, nut on the image right.

**Final:** 90 clips from 30 pieces, 12.0 min; 86 random windows, 4 manual.

**Outputs (local):** `data/interim/baseline_clips/{clips.csv, contact_sheet.jpg, rejected_windows.txt, manual_windows.txt, video/, audio/, midi/, plots/}`
(plots: `019_Vpswc_c1`, `118_VD1wc_c1`, `263_cw1wc_c1`).

---

## CP3 — Transcription ceiling (2026-11-23)

**Why:** V2A models output audio, so their notes are measured by transcribing that audio. The transcription model
makes mistakes too; running it on the *real* audio gives the best score possible (ceiling). Any gap between the
ceiling and a V2A system is the V2A model's fault. It also checks that audio ↔ MIDI alignment of our clips is right.

**Commands**

```bash
conda activate amt                     # separate env: conda env create -f envs/amt.yml; pip install -e . --no-deps
python scripts/30d_transcribe.py --system real_audio
conda activate guitar2midi
python scripts/30e_evaluate_baselines.py --run-name cp3_ceiling
```

**Model:** GAPS benchmark model (Riley et al. 2024; Kong et al. high-resolution CRNN), code
github.com/xavriley/hf_midi_transcription @ `96f6797`, weights HF `xavriley/midi-transcription-models`. Own env
`amt` because the package needs a recent torch (2.15 installed), which would break mmcv in `guitar2midi`.
Two GAPS checkpoints compared; `guitar-gaps-paper-version-12200_iterations.pth` chosen and used for all systems.

**Metrics** (`src/guitar2midi/evaluation/note_metrics.py`, unit-tested; mean over 90 clips):
onset P/R/F1 at 50 and 100 ms (mir_eval, onsets only; main metric as in GAPS and V2N), onset+offset F1, frame F1
at 25 fps, chroma similarity (pitch-class agreement per frame), onset correlation (rhythm agreement, ignores pitch).

**Result**

| system | onset F1@50 | P | R | F1@100 | onset+offset F1 | frame F1 | chroma sim | onset corr | notes/clip |
|---|---|---|---|---|---|---|---|---|---|
| real audio, paper ckpt (**ceiling**) | **93.5** | 93.5 | 93.8 | 93.7 | 63.6 | 83.0 | 0.894 | 0.905 | 35.1 |
| real audio, default ckpt | 93.5 | 94.3 | 93.0 | 93.6 | 56.4 | 80.8 | 0.872 | 0.910 | 34.3 |
| silence | 0.0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

GT: 34.9 notes per clip on average.

**What we learned**
- Ceiling onset F1 93.5 % matches the GAPS paper (Table 6: 93.4–94.3 %) → model, clip cutting and audio/MIDI alignment are correct.
- Per clip: median 95.0 %, worst 67.7 % (`051_rc1wc_c3`); no broken clip.
- Onset+offset F1 is much lower (64 %): guitar note ends are ambiguous even from audio (relevant for the offset-head question).
- Transcription of 90 clips takes ~15 s on the RTX 4080.

**Outputs:** `data/interim/baseline_clips/transcriptions/{real_audio, real_audio_defaultckpt}/` (local),
`outputs/runs/2026-11-23_cp3_ceiling/{per_clip.csv, summary.csv, summary.md, args.json}` (local).

---

## CP4 — MMAudio on the guitar clips (2026-11-23)

**Commands**

```bash
conda activate mmaudio                 # conda env create -f envs/mmaudio.yml; pip install -e . --no-deps
python scripts/30c_run_mmaudio.py
conda activate guitar2midi
python scripts/30c_plot_spectrograms.py
```

**Model:** MMAudio `large_44k_v2` (Cheng et al., CVPR 2025), code @ `974010a`, settings of the official demo
(25 Euler steps, CFG 4.5, bf16), seed 42 for every clip. Own env `mmaudio` (torch 2.15). Weights 5.9 GB in
`~/.cache/mmaudio` (+ BigVGAN in the HF cache).

**Systems**
- `mmaudio_noprompt`: silent video only.
- `mmaudio_prompt`: silent video + text "solo classical guitar".

**Result**
- 90 clips × 2 systems generated in ~9 min (~3 s per clip on the RTX 4080).
- Listening examples (silent clip + real / generated audio): `data/interim/baseline_clips/examples/<clip>__{real,mmaudio_noprompt,mmaudio_prompt}.mp4`
  for `019_Vpswc_c1`, `100_Lf1wc_c1`, `142_GD1wc_c1`, `235_Ny1wc_c1`, `303_5N1wc_c1`.
- Spectrograms real vs generated with GT notes overlaid: `examples/<clip>__spectrograms.png`.

**What we see (spectrograms, before any numbers)**
- Generated audio looks like plucked strings: sharp attacks and harmonic overtones, not noise or speech.
- Rhythm is partly right: in `100_Lf1wc_c1` the strong attacks at ~2.0, 3.0, 5.1, 6.2 s match the real recording,
  so MMAudio picks up the picking motion from the video.
- Pitches mostly do not follow the GT notes. The prompt changes little.
- To be quantified in CP7 (onset F1, chroma similarity, onset correlation).

**Leakage checks**
- 0/90 silent clips contain an audio stream.
- 0/300 GAPS YouTube IDs (train + test) are in VGGSound (MMAudio's audio-visual training set), so MMAudio has not
  seen these performances with their sound. (MMAudio's audio-text data, e.g. AudioSet captions, has no video conditioning.)

**Caveats**
- MMAudio reads our 8.00 s clips as 7.96 s (one frame), so the last 40 ms have no generated audio (same for every clip, negligible).
- MMAudio's sync encoder center-crops frames to a square: on wide shots the hands can be partly outside it.

---

## CP7 (part 1) — "How bad is MMAudio?" (2026-11-23) — old numbering, now part of CP9/CP11 (GAPS)

Done before CP5/CP6 so the main answer is available early; V2N rows follow after CP6.

**Commands**

```bash
conda activate amt
python scripts/30d_transcribe.py --system mmaudio_noprompt --audio-dir data/interim/baseline_clips/generated/mmaudio_noprompt
python scripts/30d_transcribe.py --system mmaudio_prompt   --audio-dir data/interim/baseline_clips/generated/mmaudio_prompt
conda activate guitar2midi
python scripts/30e_evaluate_baselines.py --run-name cp7_mmaudio \
    --systems real_audio mmaudio_noprompt mmaudio_prompt silence --shuffled real_audio mmaudio_noprompt mmaudio_prompt
```

**New in the evaluation**
- `timing_f50`: pluck-time F1 ignoring pitch (chords merged), so timing can be judged separately from pitch.
- `X@shuffled`: each clip scored against X's output for a clip of a *different piece*. `real_audio@shuffled` =
  "real guitar music, wrong piece" = chance level. Paired Wilcoxon test matched vs shuffled.

**Result** (90 clips, mean; F1 in %)

| system | note onset F1@50 | F1@100 | frame F1 | timing F1 (pitch ignored) | chroma sim | onset corr | notes/clip |
|---|---|---|---|---|---|---|---|
| real audio → transcription (ceiling) | **93.5** | 93.7 | 83.0 | 95.6 | 0.894 | 0.905 | 35.1 |
| MMAudio, video only | **3.3** | 6.1 | 10.7 | 35.9 | 0.198 | 0.114 | 36.8 |
| MMAudio, video + "solo classical guitar" | 3.2 | 5.9 | 10.5 | 35.7 | 0.193 | 0.110 | 36.1 |
| real guitar music, wrong piece (chance) | 2.1 | 4.0 | 9.9 | 28.3 | 0.216 | 0.00 | 35.1 |
| MMAudio, wrong clip | 1.8 | 3.0 | 7.5 | 26.7 | 0.186 | 0.00 | 36.8 |
| silence | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Matched vs shuffled (MMAudio, video only): note F1 3.3 vs 1.8 (p = 7e-4), timing F1 35.9 vs 26.7 (p = 8e-6,
better on 73 % of clips), onset corr 0.11 vs 0.00 (p = 2e-5), chroma 0.198 vs 0.186 (p = 0.45, not significant).

**What we learned**
1. **Notes: almost completely wrong.** 3.3 % note F1 vs 93.5 % possible; only 1–1.5 points above chance.
2. **Pitch / harmony: no information from the video.** Chroma similarity is not better than for a random other
   clip, and even below real guitar music from the wrong piece.
3. **Timing: a weak but real signal.** Pluck timing is clearly above chance (35.9 vs ~27 %, significant), so
   MMAudio reacts to the picking motion, but far from the 95.6 % possible.
4. **Text prompt: no effect.**
5. Note density is right (36.8 vs 34.9 notes per clip): it produces the right *amount* of guitar-like plucking.

**Summary for the supervisor (one paragraph)**

> We ran MMAudio, a state-of-the-art open-domain video-to-audio model, on 90 silent 8-second clips from the 30
> GAPS test performances and transcribed its output with the GAPS benchmark transcription model. On the real
> audio this pipeline reaches 93.5 % note F1, but on MMAudio's audio only 3.3 %, close to the 2 % obtained by
> comparing with a different piece. The generated audio sounds like a plucked guitar with roughly the right
> note density and its pluck timing follows the video slightly better than chance (36 % vs 27 % timing F1),
> but its pitches carry no information about the notes being played (pitch-class similarity equal to a random
> clip). Existing video-to-audio models therefore produce plausible guitar *sound* but not the *music*: they do
> not read the fretboard. This is the gap our visual transcription approach addresses.

**Outputs (local):** `outputs/runs/2026-11-23_cp7_mmaudio/{summary.md, summary.csv, per_clip.csv}`,
transcriptions in `data/interim/baseline_clips/transcriptions/mmaudio_{noprompt,prompt}/`.

---

## CP5 — Fretboard strips for V2N (2026-11-23)

**Goal:** turn each GAPS clip into V2N's input format: a rectified grayscale 800×144 strip of the fretboard
(V2N uses the keyboard), so the piano model can be run zero-shot in CP6. Dataset: the same 90 GAPS test clips;
from V2N only the trained model is used.

**Why tracking was added (decided 2026-11-23).** The plan was one set of clicked corners per clip, i.e. one
fixed crop. That assumes nothing moves, but in GAPS (contact sheet, CP2):
- many videos are edited productions with camera **zoom and pan**,
- players **move the guitar** even with a static camera,
- some clips contain **hard cuts** to another camera angle.
With a fixed crop the fretboard slides out of the strip during the clip, and V2N would partly fail because of
bad cropping instead of because it is a piano model, so the comparison would be unfair. Solution: click once,
then track the corners automatically through the clip. Clicking effort stays the same (one frame per clip),
it covers every kind of movement, and it is a first version of Stage 1 steps 2–4 of the main pipeline
(homography, temporal smoothing, "reuse last good warp"), so it is not throw-away work.

**How it works**
1. `scripts/30f_prepare_strip_frames.py`: hard-cut detection per clip (colour-histogram drop *or* pixel-difference
   jump > 6× the clip's normal motion); the frame to click is the middle of the longest shot.
   Result: **12 of 90 clips have hard cuts** (`027_Zpswc_c3`, `051_rc1wc_c1/c3`, `104_xf1wc_c3`, `222_W41wc_c1/c3`,
   `291_3Sswc_c1/c2/c3`, `354_-k1wc_c1/c2/c3`); in these the longest shot covers 42–85 % of the clip.
   Slow dissolves (e.g. `201_gk1wc_c2`) are not detected as cuts; the tracker quality check flags them.
2. Clicking with the existing tool (`01b_annotate_corners.py`), new: `--no-shuffle` (a video's clips in a row)
   and key `p` = paste the previous clip's clicks (static cameras: 1 s instead of ~10 s per clip).
3. `scripts/30f_make_v2n_strips.py` with `preprocessing/fretboard_tracking.py`: from the clicked frame, forward and
   backward through its shot: features in the neck area (frets, strings, wood) → Lucas-Kanade optical flow with
   forward-backward check → RANSAC homography (ignores the moving hands) → corners moved; if the neck is lost
   (< 15 inliers, invalid quad, > 25 % area jump) the last good corners are held. Corners smoothed over 5 frames.
   Frames outside the clicked shot get a black strip. Warp: nut left, fret 20 right, high-E on top, neck in the
   middle half of the strip height (fingers above/below remain visible).
4. Check: `tracking_sheet.jpg` shows per clip 3 frames with the tracked neck (green = tracked, red = held) and the
   3 strips. Clips with < 90 % tracked frames are flagged. Unusable clips (fretboard not visible) are skipped in
   the tool; V2N and MMAudio are then compared on the same subset.

**Tests:** synthetic textured neck under zoom + pan + rotation is tracked with < 2 px error from a middle frame;
a cut stops the tracking (19 unit tests pass).

**Important correction:** these clicks are on GAPS **test** clips, so they are evaluation-only and must never be
used to train the fretboard estimator (that would leak into the GAPS test evaluation). They are stored in
`data/labels/fretboard_corners/gaps_test_baseline_EVAL_ONLY.jsonl`. (The plan originally said they could be
reused as training data; that was wrong. Only the CP8 clicks on the GAPS train split can.)

**Result (after clicking all 90 frames, fret 12 everywhere)**

```bash
python scripts/30f_make_v2n_strips.py
```

| | clips |
|---|---|
| Strips made | **74** |
| Skipped while clicking (nut or fret 12 not visible: close-ups, wide/low-res shots) | 16: `027_Zpswc_c2`, `031_vpswc_c1`, `100_Lf1wc_c1`, `142_GD1wc_c2`, `201_gk1wc_c1/c2/c3`, `208_c41wc_c2/c3`, `222_W41wc_c3`, `247_sy1wc_c1/c2`, `291_3Sswc_c1/c2`, `354_-k1wc_c2`, `373_4w1wc_c1` |
| Flagged: < 90 % of frames tracked (all because of hard cuts; frames after the cut are black) | 8: `027_Zpswc_c3` 84 %, `051_rc1wc_c1` 67 %, `051_rc1wc_c3` 81 %, `104_xf1wc_c3` 72 %, `222_W41wc_c1` 85 %, `291_3Sswc_c3` 56 %, `354_-k1wc_c1` 63 %, `354_-k1wc_c3` 66 % |
| Frames where the tracker lost the neck | 0 (median 100–390 inlier features per frame) |

**Visual check** (`strips/tracking_sheet.jpg` + close-ups of the lowest-similarity clips):
- Strips are correct in orientation and content: neck horizontal, frets vertical, nut left, soundhole right,
  fingers visible above/below the neck. 640×480 and smaller videos give blurry strips (`019_Vpswc`, `358_441wc`).
- Low strip-to-reference similarity was mostly caused by hands moving over the neck, not by drift.
- **Known failures:** (1) dissolves (gradual cross-fades) are not detected as cuts and the tracker follows the
  blend: first ~2 s wrong in `375_1w1wc_c1` and `341_1M1wc_c2`; (2) slight drift at the strip edges near the end
  of `100_Lf1wc_c3` (neck stays in the strip). These few frames cannot change the zero-shot V2N conclusion; for
  the main pipeline, dissolve detection and an appearance check against the reference frame are needed.

**Lesson for the main pipeline:** with 16/90 clips unusable (no full fretboard in view) and 8/90 with cuts,
~18 % of GAPS test clip time has no usable fretboard view; the final model must handle missing/partial views
(e.g. hold or mask), and the GAPS visibility audit should report this per piece.

**Outputs (local):** `data/interim/baseline_clips/strips/{<clip>.npy, strips.csv, tracking_sheet.jpg}`,
clicks `data/labels/fretboard_corners/gaps_test_baseline_EVAL_ONLY.jsonl`.

### CP5 addendum — masked evaluation (2026-11-23)

**Problem:** in 8 clips with camera cuts the strips are black outside the clicked shot, and in 2 clips a
dissolve gives a wrong view for the first frames. V2N cannot see anything there, so counting the notes in
those parts as V2N errors would be unfair (our cropping's fault, not V2N's).

**Decision:** evaluate only the time with a valid fretboard view, for *every* system (also MMAudio and the
ceiling), so all rows of the table use exactly the same clips and frames. Chosen over clicking extra frames in
the other shots (~10 more clicks) because it needs no extra annotation and the lost time is small.

**How**
- `30f_make_v2n_strips.py` writes `strips/<clip>_valid.npy` (per 25 fps frame): inside the clicked shot and not
  listed in `data/interim/baseline_clips/invalid_frames.txt`. Invalid frames get a black strip.
- `invalid_frames.txt` (checked by eye on the strips): `375_1w1wc_c1 0–64` and `341_1M1wc_c2 0–64` (dissolves).
- `note_metrics.evaluate(..., valid=mask)`: only notes with a valid onset frame are scored; frame F1, chroma and
  onset correlation use valid frames only (unit-tested).
- `30e_evaluate_baselines.py --mask-dir data/interim/baseline_clips/strips`: only the 74 clips with strips.

**Masked subset:** 74 clips, 96.1 % of their frames valid; 10 clips flagged (< 90 % valid: 8 cuts + 2 dissolves).

**MMAudio on the masked subset** (run `2026-11-23_cp7_mmaudio_masked`) — same picture as on all 90 clips:

| system | note F1@50 | timing F1 | chroma sim | onset corr |
|---|---|---|---|---|
| real audio (ceiling) | 93.6 | 95.4 | 0.892 | 0.903 |
| MMAudio, video only | 3.1 | 35.5 | 0.205 | 0.111 |
| MMAudio + prompt | 3.0 | 35.7 | 0.203 | 0.105 |
| real music, wrong piece (chance) | 2.1 | 28.1 | 0.213 | −0.01 |

**What "masked subset" means:** (1) only the 74 clips with clicked corners (the 16 skipped clips are left out),
and (2) inside those clips only the frames where the tracked box shows the correct fretboard: the clicked camera
shot, minus the dissolve frames. Example: `291_3Sswc_c3` is valid from frame 88 to 200, so a GT note at 1.0 s
(frame 25) is ignored and one at 5.0 s (frame 125) is scored, for every system.

**Why MMAudio was re-evaluated on it, and why the numbers hardly change**
- Purpose: a *representativeness check*. Dropping 16 clips and some frames could have removed especially easy or
  hard material and shifted the results. All 90 vs masked 74: ceiling 93.5 → 93.6, MMAudio 3.3 → 3.1, chance
  2.1 → 2.1. Nearly identical, so the subset is representative of the GAPS test clips and results on it are
  comparable with the full-set results.
- The mask hardly affects MMAudio by design: MMAudio always sees the full original video (not the strips), and
  its score is already near chance. The mask exists for **V2N**, which only sees the strips and would otherwise
  be charged for notes in black (no-view) frames.

From now on the masked subset is the reference for all rows that include V2N.

## CP6 — V2N zero-shot on the guitar strips (2026-11-24)

**Setup.** Public checkpoint `v2n_pianovam.safetensors` (release v0.1, trained on PianoVAM), V2N repo at commit
`a6408c4` in `~/external/V2N`, env `v2n` (`envs/v2n.yml`). Wrapper `guitar2midi.baselines.v2n` uses V2N's own
model, window stitching and note decoder unchanged; only the input loading is ours (our 800×144 `.npy` strips instead
of their HDF5). Same settings as V2N's test time: 1 s windows, stride 13 frames, centre stitching, onset/frame
threshold 0.5, fp32. Script `scripts/30g_run_v2n.py` → `transcriptions/v2n_zeroshot/`, probabilities in
`v2n_probs/`, plots in `plots/v2n/`. 74 clips in 28 s.

**Positive control first (is our wrapper right?).** `scripts/30g_check_v2n_piano.py` runs the wrapper on one
PianoVAM test video (`2024-02-17_21-44-37`, 178 s), preprocessed with V2N's own warp function. Result
(`outputs/runs/2026-11-24_cp6_v2n_piano_check/`): 538 notes, identical to V2N's shipped prediction for that file
(onset F1 ours vs shipped = **100 %**), and 94.3 % onset F1 vs GT (paper, whole test set: 94.7 %). So the wrapper
reproduces V2N exactly, and whatever it does on guitar is V2N's behaviour, not a bug in our input path.

**Result on guitar** (run `2026-11-24_cp7_v2n_masked`, masked subset, 74 clips):

| system | note F1@50 | timing F1 | frame F1 | chroma sim | onset corr | notes/clip |
|---|---|---|---|---|---|---|
| real audio (ceiling) | 93.6 | 95.4 | 82.8 | 0.892 | 0.903 | 32.8 |
| MMAudio, video only | 3.1 | 35.5 | 10.3 | 0.205 | 0.111 | 33.6 |
| **V2N zero-shot** | **0.0** | **0.0** | **0.0** | 0.000 | −0.001 | **0.0** |
| silence | 0.0 | 0.0 | 0.0 | 0.000 | 0.000 | 0.0 |

V2N predicts **one note in 74 clips** (73 clips empty), so on every metric it equals the silence baseline.

**Is there a signal below the threshold?** No. The onset probabilities stay around 1e-3 (max 0.50 in one clip),
as static horizontal bands at low piano pitches that do not change when notes are played (see the log-scale panel
in `plots/v2n/*.png`). Threshold-free check: correlation of V2N's per-frame max onset probability with GT onset
times is r = −0.026 for the matched clip vs −0.022 for a different piece (matched better on 47 % of clips,
Wilcoxon p = 0.67). So V2N carries no timing information about guitar, and lowering the threshold would only add
random notes.

**Why (interpretation).** V2N was trained on one fixed top-down camera over one piano. The S2S slope prior and
all heads assume a keyboard: white/black key pattern, fingers pressing down into the keys, a 100 px margin below the
keys. A fretboard strip (frets as thin vertical lines, strings horizontal, the fretting hand often from above, motion
blur) is far out of its training distribution, and the model answers "no key pressed". This matches V2N's own
cross-dataset result (transfer collapses when the geometry differs). Nut-left orientation was a deliberate choice
(low pitches left, as on the keyboard); other orientations were not tried, because with no timing signal at all a
flip cannot create one.

**Takeaway for the thesis.** Neither existing route works on guitar video: V2A (MMAudio) gets rhythm weakly
(timing F1 35.5 vs chance ~27) but almost no pitch (note F1 3.1 vs chance 2.1); the closest visual transcription
model (V2N) outputs silence. This motivates CP8 (fine-tune V2N on guitar) and the guitar-specific pipeline.

**Open (Luckey, 2026-11-24): the 0.0 result does not look right yet — to be re-examined before CP7 is
finalised.** Things to check then (none done yet):
- Strip geometry vs V2N's piano crop: V2N's crops include a 100 px margin below the keys (hands come from there);
  ours put the neck in the middle 50 % of the height. Try a crop/orientation closer to the piano layout
  (e.g. horizontal flip, vertical flip, neck in the top part) on a few clips and see if the probabilities move at all.
- Check the input statistics (brightness/contrast) of our strips against PianoVAM strips.
- Lower decoding thresholds only as a diagnostic (not for the table), to see whether any timing structure appears.
- If V2N still stays silent, keep 0.0 as the zero-shot result; the positive control already rules out a wrapper bug.

Next step after that: CP8 draft plan in [2026-11-24_v2n_guitar_adaptation_plan.md](2026-11-24_v2n_guitar_adaptation_plan.md)
(train the V2N architecture on GAPS guitar strips; the released V2N uses no pretrained foundation model — its
ResNet-18 is trained from scratch on piano — but the code has an ImageNet-22k ConvNeXt-T option).

---

## CP7 — GuiFiR-Vid preprocessing (2026-11-24)

**Commands**
```
python scripts/31a_make_guifir_clips.py                                                   # env guitar2midi
python scripts/30d_transcribe.py --clips-dir data/interim/baseline_clips_guifir --system real_audio   # env amt
python scripts/31a_check_guifir_tab.py                                                    # env guitar2midi
```
Outputs in `data/interim/baseline_clips_guifir/`: `clips.csv`, `contact_sheet.jpg`, `video/ audio/ tab/`,
`strips/` (+ `tracking_sheet.jpg`), `transcriptions/real_audio/`, `tab_check_real_audio.csv`, `plots/tab_*.png`.

**Clips.** GuiFiR-Vid test split = 100 clips of 10 s from 32 songs. One eval clip per song (the clip with the most
tab events in its best 8 s window) → **32 clips, 4.3 min**, median 19 tab events per clip, 807 tab pitches in total.
Source resolution 640×360 (23), 1920×1080 (6), 3840×2160 (3); clips are downscaled to ≤ 1280 px wide (new
`max_width` option of `clips.cut_video`), 25 fps. Audio comes from the same mp4, so no sync correction is needed.
No hard cuts in any clip. Most frames show tab/score overlays (tutorial videos); the strips only see the neck.

**Strips without clicking.** The CP5 tracker is seeded with GuiFiR's GT corners (manual, nut + fret 20) of the tab
frame closest to the window centre. The other 604 GT-corner frames in the windows measure the tracking error:
median of clip medians **1.3 px** (640×360 scale), worst clip 10.3 px (`acoustic_Unholy_2_g1`), 7.0 px
(`classic_Chopin_3_g1`), all others ≤ 3.6 px. Coverage 100 % in all 32 clips. Tracking sheet checked: all quads on the
neck. (For comparison: GuiFiR's own FPE reports corner errors of several px; our tracker is near the annotation noise
here because the cameras are static.)

**Reference transcription** (GAPS model, `gaps_paper` checkpoint, on the real audio): median 29 notes per clip.

**Tab check — what the tab is.** GuiFiR paper §III: val/test tablature is **manually** transcribed (only part of
train is pseudo-GT from TabCNN), and annotated frames are picking moments. So the test tab is a real human label,
but sparse (only picked strings at ~20 frames per clip) and without offsets. The string order is not documented, so
4 readings were scored against the reference:

| tab reading | onset ±100 ms | sounding | chroma |
|---|---|---|---|
| index 0 = **high E**, capo added | **69.9 %** | **83.0 %** | 71.5 % |
| index 0 = high E, capo ignored | 20.2 | 27.6 | 22.2 |
| index 0 = low E, capo added | 3.7 | 8.7 | 22.4 |
| index 0 = low E, capo ignored | 5.3 | 13.0 | 16.4 |

→ `frame_tab[0]` is the **high E string** and **fret + capo** gives the pitch (unambiguous). Time offset: tab frames
are about one video frame (~30 ms) after the audio onset (global scan, best at −0.02 to −0.04 s); inside the ±100 ms
tolerance, so no correction.

**Result: the reference finds 69.9 % of the tab pitches as onsets (per clip median 79.6 %), 83 % as sounding notes.**
8/32 clips below 50 %. Reasons seen in the plots / shift scan:
- the transcriber merges repeated picks of the same pitch into one long note on steel-string guitar
  (e.g. `YlangYlang_9_g1`, 81 % overall), so repeats count as misses — a reference weakness, not a tab error;
- a few clips match only with the tab shifted by ~0.1 s (`acoustic_Mephisto_4_g1` 39 → 92 %, `acoustic_OnlyYou_2_g1`
  50 → 88 %) or by −1 semitone (`acoustic_YourName_2_g1` 0 → 88 %: capo 6, maybe tuned down / capo off by one);
- 4 clips (`CinnamonGirl_2`, `acoustic_CanonD_1`, `classic_StarWars_1`, `StudyInAMinor_3`) do not match under any
  shift (≤ 36 %); the transcription has long sustained notes unrelated to the tab. Not resolved; kept in the set
  (no cherry-picking), listed as low-agreement clips.

**What this means for CP9–CP11.** On GuiFiR the pseudo-GT reference is decent but clearly weaker than on GAPS
(GAPS ceiling 93.5 % onset F1 against real MIDI). Every GuiFiR row will be reported twice: note metrics against the
reference, and tab onset recall (same tab reading for all systems). The reference itself gets 69.9 % tab recall,
which is the GuiFiR "ceiling" for that column.

**Code.** New `baselines/clips_guifir.py` (tab readings, window choice, audio cut, `tab_recall`),
`scripts/31a_make_guifir_clips.py`, `scripts/31a_check_guifir_tab.py`; `30d_transcribe.py --clips-dir`;
tracking-sheet drawing moved from `30f_make_v2n_strips.py` into `fretboard_tracking.tracking_block/save_sheet`
(30f output unchanged); `clips.cut_video(max_width=...)`.

---

## CP8 — magcil preprocessing (2026-11-24, part 1: clips + reference; strips wait for corner clicks)

**Data.** No download: `~/Downloads/guitar_style_dataset-v1.0.0.zip` (GitHub commit `eb27d7b`) extracted unchanged
to `data/raw/magcil/` (14 GB, 49 s; `SOURCE.txt` records the origin). Paper copied to
`docs/papers/magcil_guitar_style_dataset.pdf` (Mitsou et al., Data in Brief 52, 2024; CC BY-NC-ND 4.0).
549 recordings, **one guitarist**, smartphone video (1080p, 30 fps), home studio; 3 electric guitars (carvin,
palm-bay, rwg; humbuckers) × 3 amp simulations (dc-modern, plexiglass, sl100); 9 techniques. The wav files were
extracted from the mp4s. Durations differ a lot by technique: bend 2–5 s, alternate picking / legato / tapping /
sweep median 3–4 s (max 10–22 s), hammer-on / pull-off / slide 17–42 s. Some mp4s carry `rotate=180` metadata
(OpenCV ignores it on the raw file, ffmpeg applies it when cutting → clips are upright); some are mirrored (front
camera). View: close-up, front, fretboard large and fully visible in almost all frames.

**Clips** (`scripts/31b_make_magcil_clips.py` → `data/interim/baseline_clips_magcil/`): 3 per technique, one per
guitar/amp pair (carvin/dc-modern, palm-bay/plexiglass, rwg/sl100), the longest recording of each pair, centred
window of 8 s; recordings shorter than 8 s are used whole (minus 0.1 s at each end) → **27 clips, 3.4 min**, 4 clips
shorter than 8 s (3 bend clips of 3.2–3.4 s, one vibrato clip of 7.3 s); `clips.csv` has a `length_s` column
(30e must use it in CP9). Sync of the wav vs the mp4's own audio: correlation ≥ 0.99; lag 0 except a constant
−21 ms on 4 clips (1024 samples at 48 kHz = AAC priming), corrected as for GAPS. Contact sheet checked: all upright,
guitar visible in every clip.

**Reference transcription** (GAPS model on the real audio, env amt): median 63 notes per clip (7.9 notes/s).

**Spot check** (`scripts/31b_spot_check_magcil.py`, no note labels exist):
- Only 2 notes in total fall outside E2–E6.
- Score check: the exercise MuseScore files give the pitch classes each exercise uses (recordings are played
  from different positions, so best exercise of the class + best transposition). Median **98 %** of transcribed
  notes are in that set vs **58 %** chance (set size / 12); scales/arpeggio classes 98–100 %, hammer-on/pull-off
  83–94 % (chance 33 %), vibrato 62–78 % (chance 33–50 %: vibrato pitch wobble gives neighbour notes).
- Bend clips get 1–2 notes: correct, each clip is one picked note bent upward (spectrogram).
- Slide clips get only 9–18 notes in 8 s (1–2 notes/s) although the exercise is a scale: notes reached by sliding
  are not re-picked, so the transcriber (trained on plucked classical guitar) mostly misses them. Reference is
  incomplete there.
- Distorted electric sound does not break the model: alternate picking spectrogram shows transcribed notes on the
  played pitches.
So the reference is usable on magcil, weaker on slide (missed notes) and vibrato (extra neighbour notes).

**Strips: waiting for clicks.** `30f_prepare_strip_frames.py --clips-dir … --no-cuts` exported one frame per clip.
`--no-cuts` because the cut detector flagged two "cuts" in `class_7_carvin_dc-modern_1_3_m1` that are a lighting
change (blue light) in one continuous take (checked frame by frame); the recordings are single takes.
Both 30f scripts now take `--clips-dir` (default GAPS, unchanged behaviour).

### CP8 part 2 — strips (2026-11-24)

Corners clicked by Luckey in the web tool (nut + fret 12, all 27 frames):
`data/labels/fretboard_corners/magcil_baseline_EVAL_ONLY.jsonl` (evaluation only; exclude these recordings if magcil
becomes training data). **4 skipped** (fretboard not usable on the clicked frame): `class_0_carvin_dc-modern_3_1`
(alternate picking), `class_2_carvin_dc-modern_3_1` and `class_2_rwg_sl100_3_3` (tapping), `class_8_rwg_sl100_1_1`
(bend). Then
```
python scripts/30f_make_v2n_strips.py --clips-dir data/interim/baseline_clips_magcil \
    --annotations data/labels/fretboard_corners/magcil_baseline_EVAL_ONLY.jsonl
```
→ **23 clips with strips**, coverage 100 % in all (no lost frames, median 295–400 inliers; one continuous shot per
clip). Tracking sheet checked; two quads that looked off at thumbnail size (`class_1_carvin_dc-modern_3_1`,
`class_2_palm-bay_plexiglass_3_1`) were checked at full size: clicks correct, and the tapping strip is stable over
the whole clip (frets stay in the same columns, frames 0–199). The black block at the left of some strips is a fret
wrap (string damper) right after the nut, not a tracking error.

Masked subset for CP9–CP11 on magcil: the 23 clips with strips (all frames valid), same rule as GAPS (74 clips).
Every technique keeps ≥ 1 clip with strips (tapping: 1).

---

## CP9 — MMAudio on all datasets (2026-11-24)

**Commands** (GAPS outputs from CP4 reused; same model `large_44k_v2`, seed 42)
```
python scripts/30c_run_mmaudio.py --clips-dir data/interim/baseline_clips_guifir      # env mmaudio
python scripts/30c_run_mmaudio.py --clips-dir data/interim/baseline_clips_magcil
python scripts/30d_transcribe.py --clips-dir <dir> --system <mmaudio_noprompt|mmaudio_prompt> --audio-dir <dir>/generated/<system>  # env amt
python scripts/30e_evaluate_baselines.py --clips <dir> --run-name cp9_mmaudio_<ds>_masked --mask-dir <dir>/strips \
    --systems real_audio mmaudio_noprompt mmaudio_prompt silence --shuffled real_audio mmaudio_noprompt
python scripts/31a_check_guifir_tab.py --system <system>                              # GuiFiR only
python scripts/30c_plot_spectrograms.py --clips-dir <dir>
```
Prompts per clip set (`mmaudio_prompt`, written to `generated/mmaudio_prompt/prompt.txt`): GAPS "solo classical
guitar", GuiFiR "solo acoustic guitar", magcil "solo electric guitar". Clips are generated at their own length
(magcil bend ≈ 3.4 s). 118 generations in ≈ 6 min.

**Script changes.** `30c_run_mmaudio`, `30c_plot_spectrograms` take `--clips-dir`. `30e_evaluate_baselines`:
reference = `<clips>/midi` (real MIDI) if present, else `transcriptions/real_audio` (pseudo-GT; printed and stored
in `args.json` as `label_source`); per-clip length from `clips.csv` `length_s`; shuffled partner = another
piece/song/technique. Regression check: re-running GAPS (`2026-11-24_cp9_mmaudio_gaps_masked`) gives a summary
table identical to `2026-11-23_cp7_mmaudio_masked`. `31a_check_guifir_tab` now always uses the CP7 tab reading
(high E first + capo) for every system.

**Results** (masked subset = clips with strips; note F1 etc. in %, mean over clips):

| dataset (reference) | clips | system | note F1@50 | note F1@100 | frame F1 | timing F1 | chroma sim | onset corr | notes/clip |
|---|---|---|---|---|---|---|---|---|---|
| GAPS (real MIDI) | 74 | real audio (ceiling) | 93.6 | 93.8 | 82.8 | 95.4 | 0.892 | 0.903 | 32.8 |
| | | MMAudio, no prompt | 3.1 | 5.9 | 10.3 | 35.5 | 0.205 | 0.111 | 33.6 |
| | | MMAudio, prompt | 3.0 | 5.9 | 10.6 | 35.7 | 0.203 | 0.105 | 33.9 |
| | | real audio, other piece (chance) | 2.1 | 4.0 | 9.8 | 28.1 | 0.213 | −0.011 | 33.4 |
| GuiFiR-Vid (pseudo-GT) | 32 | MMAudio, no prompt | 2.7 | 5.8 | 10.8 | 27.5 | 0.165 | 0.014 | 38.1 |
| | | MMAudio, prompt | 2.8 | 5.3 | 11.0 | 28.0 | 0.170 | 0.030 | 38.4 |
| | | real audio, other song (chance) | 1.6 | 3.5 | 9.4 | 29.3 | 0.196 | 0.048 | 31.5 |
| magcil (pseudo-GT) | 23 | MMAudio, no prompt | 5.9 | 11.2 | 7.0 | 46.8 | 0.073 | 0.066 | 47.4 |
| | | MMAudio, prompt | 6.6 | 12.6 | 8.4 | 49.9 | 0.114 | 0.083 | 43.4 |
| | | real audio, other technique (chance) | 4.3 | 7.3 | 5.2 | 52.1 | 0.128 | 0.023 | 50.8 |

(On the pseudo-GT sets the real-audio row is 100 by construction and is left out.)

Matched vs shuffled MMAudio output (paired Wilcoxon): **GAPS** timing F1 35.5 vs 25.8, p = 4e-5, note F1 3.1 vs 1.6, p = 0.004;
**GuiFiR** timing 27.5 vs 26.7 (p = 0.66), note F1 2.7 vs 1.7 (p = 0.11); **magcil** timing 46.8 vs 44.0 (p = 0.82),
note F1 5.9 vs 3.2 (p = 0.075). Unmasked magcil (all 27 clips, `cp9_mmaudio_magcil_all27`): note F1 7.0 vs 4.1,
p = 0.023, timing p = 0.55 — the same picture.

**GuiFiR tab check** (share of manual tab pitches found as onsets ±100 ms; same tab reading for all):
reference (real audio) **69.9 %**, MMAudio no prompt **6.1 %**, prompt **5.3 %**, chance (real-audio transcription
of another song) **3.0 %**.

**Reading.**
- MMAudio produces plausible guitar audio on every dataset (spectrograms: plucked acoustic on GuiFiR, distorted
  electric on magcil, sustained notes and strong onsets) but **the notes are not the played notes** anywhere:
  note F1 3–7 %, at or just above the chance level of the same dataset.
- On GAPS the visual signal was mainly rhythm (timing F1 +10 points over the shuffled output, onset correlation 0.11 vs −0.01). On GuiFiR and magcil
  even that disappears: MMAudio's onset timing is no better than with the video of another piece. Plausible
  reasons: GuiFiR clips are tutorial videos (the hand is small in the frame, tab overlays dominate), magcil is fast
  playing (8–10 notes/s; picking is too fast for MMAudio's 8 fps CLIP / 25 fps sync features to follow).
- The prompt changes nothing significant (magcil +0.7 points note F1, within noise).
- On magcil the chance level of timing F1 is high (52 %) because the exercises are fast, even streams of notes,
  so any dense note stream matches half of the onsets; timing F1 must always be read against its chance row.

Outputs: `outputs/runs/2026-11-24_cp9_mmaudio_{gaps,guifir,magcil}_masked/`, `…_magcil_all27/`;
listening examples + spectrograms in `<clips-dir>/examples/`; tab check in
`data/interim/baseline_clips_guifir/tab_check_<system>.csv`.

---

## CP10 — V2N zero-shot on all datasets + re-check of the 0.0 (2026-11-24)

**Commands** (env v2n unless noted)
```
python scripts/30g_run_v2n.py --clips-dir <dir> [--flip none|h|v|hv] [--layout mid|top] [--norm]
python scripts/30g_strip_stats.py                       # input statistics piano vs guitar strips
python scripts/30g_v2n_recheck.py --run-name cp10_v2n_recheck
python scripts/30e_evaluate_baselines.py --clips <dir> --run-name cp10_v2n_<ds>_masked \
    --systems real_audio v2n_zeroshot silence --mask-dir <dir>/strips          # env guitar2midi
python scripts/31a_check_guifir_tab.py --system v2n_zeroshot                    # env guitar2midi
```

**Zero-shot result (default strips, as in CP6).** GuiFiR-Vid 32 clips: **0 notes**; magcil 23 clips: **0 notes**;
GAPS 74 clips: 1 note (CP6). All metrics 0.0 = silence on all three datasets; GuiFiR tab recall 0.0 %.

**Re-check of the 0.0 (Luckey's open point from CP6), every item of the CP6 checklist done:**
1. *Strip layout / orientation.* V2N's piano crop (`data/preprocess_video.py`): keyboard corners map to the strip
   corners with `bottom_margin: 100` px added below the near edge, so the keys fill the top of the strip and the
   hands come in from below. Ours: neck in the middle half, nut left, high E on top. Tested (new
   `v2n.transform_strips`): flips none / h (nut right) / v (low E on top) / hv (rotated 180°) × layouts mid (ours) /
   top (neck in the top 2/3 + margin below, piano-like; with v the fretting fingers come from below as on the piano).
2. *Input statistics* (`30g_strip_stats.py`, run `2026-11-24_cp10_strip_stats`): our strips are darker and flatter
   than V2N's piano strips — median frame mean 94–113 vs 155, std 54–60 vs 85, edge density 0.30–0.37 vs 0.45.
   → added variant `--norm`: every frame rescaled to the piano mean/std. Total: 4 flips × 2 layouts × 2 norm =
   **16 variants × 3 datasets = 48 runs**.
3. *Lower thresholds* (diagnostic only) 0.5 / 0.2 / 0.1 / 0.05, plus threshold-free tests: correlation of V2N's
   onset activity with the reference onsets (timing: max over pitches; pitch: full 88-key onset roll ±1 frame),
   matched clip vs a clip of another piece, paired Wilcoxon.

Result (run `2026-11-24_cp10_v2n_recheck`, full table in its `summary.md`):
- **No variant produces notes**: at threshold 0.5 at most 6 notes on a whole dataset (GuiFiR hv/mid/norm), mostly
  0–1. Median max onset probability per clip 0.002–0.07; occasional single spikes up to 0.95.
- **Onset F1 is 0.0 for all 48 runs even at threshold 0.05** (≤ 3 notes per clip there); timing F1 ≤ 2.6 %.
- **No timing or pitch signal without a threshold**: matched r between −0.10 and +0.01, never above the shuffled
  r in a meaningful way. Only 2 of 96 tests reach p < 0.05 (GAPS default timing p = 0.033, GuiFiR h/top timing
  p = 0.011), and both go the *wrong* way (matched clip correlates less than the shuffled one) — what 96 tests give
  by chance. (In CP6 the same GAPS check, done with a different onset curve, gave p = 0.67; neither shows a signal.)
- The onset-probability maps (`<clips-dir>/plots/v2n/*`) show static horizontal bands at fixed pitches that do not
  change when notes are played, for every variant.

**Conclusion.** The 0.0 is not caused by our strip orientation, layout or brightness: V2N's piano model gives no
note, timing or pitch signal on guitar strips in any of the 16 variants on any of the 3 datasets, while the same
wrapper reproduces V2N exactly on piano (CP6 positive control). V2N zero-shot = silence is the final baseline
result; the row in the results table uses the default strips (variants only in the text / appendix).

**Code.** `v2n.transform_strips` (flip / layout / norm), `v2n.plot_roll(ref_label=…)`; `30g_run_v2n.py` takes
`--clips-dir --flip --layout --norm --system` (variant outputs in `transcriptions/v2n_zeroshot_<flip>_<layout>[_norm]`,
`v2n_probs/<system>/`); new `30g_v2n_recheck.py`, `30g_strip_stats.py`. Default run unchanged (GAPS CP6 outputs kept).

---

## CP11 — Results table + supervisor summary (2026-11-24)

**Commands** (env guitar2midi)
```
python scripts/30e_evaluate_baselines.py --clips <clips-dir> --run-name cp11_<gaps|guifir|magcil> --mask-dir <clips-dir>/strips \
    --systems real_audio mmaudio_noprompt mmaudio_prompt v2n_zeroshot silence --shuffled real_audio mmaudio_noprompt
python scripts/30i_results_table.py
```
One 30e run per dataset with all systems (numbers identical to the CP9/CP10 runs). `30i_results_table.py` reads
them, adds the GuiFiR tab-recall column (same shuffled pairing as 30e) and the paired Wilcoxon tests MMAudio vs
mismatched video, and writes `thesis/tables/baseline_results.tex` (booktabs + `multirow`, now loaded in
`thesis/main.tex`). Compiled with tectonic (env `latex`): the first version (9 columns scaled to `\textwidth`) came out with a tiny font, so the dataset moved from a column to a header row above each block, headers became two short lines (Note F1 50/100 ms, …) and system names shorter → fits at `\small` without scaling, no overfull box; caption now states the clip length (8 s or whole recording, magcil bends ≈ 3 s) plus
`outputs/runs/2026-11-24_cp11_results_table/{table.md, table.csv, tests.csv}`.

Table layout: one block per dataset (label source + clip count in the first column); rows real audio (GAPS:
ceiling; pseudo-GT sets: only its tab recall, the note metrics would be 100 by construction), MMAudio ± prompt,
V2N zero-shot, MMAudio with a mismatched video, chance (real audio of another piece), silence; * = MMAudio better
than with a mismatched video (p < 0.05) — only on GAPS (note F1 p = 0.004, timing p = 4e-5, onset r p = 2e-4).

Supervisor summary: `docs/notes/2026-11-24_baseline_summary_for_supervisor.md` (short answer, setup, compact
table, four findings, next steps, caveats). Not sent; for Luckey to review first.

---

## CP12 — Full-string strips nut → bridge (2026-11-24)

**Why.** The fretboard strips (nut → fret 20) show the fretting hand, i.e. mostly the pitch. *When* a note sounds is
decided by the picking hand over the soundhole / near the bridge, outside those strips; open strings, repeated
notes and which strings of a held chord are plucked cannot be seen from the fretting hand.

**Commands** (env guitar2midi, V2N in env v2n)
```
python scripts/30f_make_v2n_strips.py [--clips-dir … --annotations …]   # rerun once: now also saves <clip>_corners.npy
python scripts/31a_make_guifir_clips.py                                   # rerun once (clip files reused, no re-cut)
python scripts/30j_make_full_strips.py --clips-dir <clips-dir>            # → <clips-dir>/strips_full/
python scripts/30g_run_v2n.py --clips-dir <clips-dir> --strips <clips-dir>/strips_full --system v2n_zeroshot_full
python scripts/30e_evaluate_baselines.py --clips <clips-dir> --run-name cp12_v2n_full_<ds> \
    --systems v2n_zeroshot v2n_zeroshot_full silence --mask-dir <clips-dir>/strips
```

**How.** The tracked corners (nut + fret 20) per frame are now saved (`strips/<clip>_corners.npy`; the reruns of
30f / 31a reproduce all 129 existing strip files byte-identically, checked with md5). `fretboard_grid.extend_corners`
maps the template neck plane (nut = 0, fret 20 = 1) through the corner homography and takes the points at
`BRIDGE_X = 1 / (1 − 2^(−20/12)) = 1.46` (bridge = full scale length, fret 20 at 1 − 2^(−20/12) of it); unit-tested
on a frontal neck. Same strip format (800×144, nut left, high E on top, strings in the middle half); fret 20 now at
x ≈ 548. Same valid-frame masks as the fretboard strips, so old and new rows use the same frames.

**Check** (`strips_full/tracking_sheet.jpg`, full-size examples `outputs/figures/full_strip_examples_*.jpg`):
- **Geometry is right:** on a classical guitar in GuiFiR (`classic_Chopin_3_g1`) the extrapolated end lands exactly
  on the bridge saddle; soundhole and plucking fingers appear where expected in wide shots (GAPS `043_bc1wc_c2`,
  GuiFiR `YlangYlang_9_g1`).
- **Picking hand visible** in wide / medium shots: GAPS and GuiFiR mostly, magcil too (electric guitars have 24
  frets, so the strip passes the end of the fretboard to the pickups, where the picking hand is).
- **Out of frame in close-ups:** in tight GAPS close-ups (`051_rc1wc_c1`, `263_cw1wc_c1`) the body / bridge is
  outside the camera frame → the right part of the strip is black and the picking hand is not visible. A camera
  limitation, not a bug. Black share of the full-string strips (valid frames): GAPS median 5 % (mean 9 %; 16/74
  clips > 20 %, 1 > 40 %), GuiFiR median 0 % (2/32 > 20 %), magcil median 21 % (13/23 > 20 %, none > 40 %; the bridge
  is outside the phone frame in every clip, the picking hand over the pickups is still in). Both bridge corners
  inside the image: GAPS median 14 % of frames, GuiFiR 34 %, magcil 0 % — usually only the far end is cut off.
- No degenerate extensions (0 frames).

**V2N zero-shot on the full-string strips:** **0 notes** on all three datasets (GAPS 74, GuiFiR 32, magcil 23 clips;
max onset prob median 0.002–0.007), all metrics 0.0 — same as the fretboard strips (runs
`2026-11-24_cp12_v2n_full_{gaps,guifir,magcil}`). As expected: the piano model has never seen a guitar, so showing
the picking hand does not help it. The real picking-hand test is CP13 run D (trained on full-string strips) vs run A.

**For CP13.** Full-string strips work from the same clicks/tracking, so run D's training strips cost no extra
annotation. Expect the picking-hand benefit mainly on wide shots; on close-ups (part of GAPS) the strip end is black.

**Code.** `fretboard_grid.BRIDGE_X`, `extend_corners` (+ unit test); 30f and 31a save `<clip>_corners.npy` (31a
reuses existing clip files unless `--recut`); new `scripts/30j_make_full_strips.py`; 30g_run_v2n and 30g_strip_stats
skip `*_corners.npy` when listing clips.

---

## CP13 step 1 — Availability check of more V2A / V2M models (2026-11-25)

Checked from the repos, model cards, licences and papers (no installs yet). GPU: RTX 4080 16 GB. We work in
Würzburg (EU), which matters for one licence.

| Model | Type | Code | Weights | Licence | VRAM (stated) | Fit for us |
|---|---|---|---|---|---|---|
| MMAudio (done, CP4/CP9) | V2A | MIT | HF, CC-BY-NC 4.0 | research ok | ~6 GB fp16 | done |
| **ThinkSound** (NeurIPS 2025) | V2A (video + caption/CoT text) | yes (`predict.py`) | HF `liuhuadai/ThinkSound` (~1.3 B params) | Apache-2.0 + "research/education only, no commercial use"; VAE: Stability AI Community | not stated; half-precision option | **yes**: CoT is a text string computed upstream (`extract_latents`), so a fixed caption should work (verify at install); 44.1 kHz, duration set per run |
| **FoleyCrafter** (IJCV 2026) | V2A (Auffusion + semantic/temporal adapters) | yes | HF `ymzhang319/FoleyCrafter` + Auffusion base | Apache-2.0 (check Auffusion for commercial) | not stated (Auffusion-size, should fit) | **yes**, different design (text-to-audio model + video adapters) |
| PrismAudio (ThinkSound successor) | V2A | yes (branch) | HF `FunAudioLLM/PrismAudio`, 518 M | as ThinkSound | not stated | backup (needs a structured CoT string) |
| HunyuanVideo-Foley | V2A | yes | HF, XXL 20 GB / XL 16 GB (8–12 GB with offload) | **Tencent Hunyuan Community Licence: "does not apply in the European Union, UK and South Korea"; use outside the territory is unlicensed**; outputs may not be used to improve other AI models | XL fits with offload | **blocked by licence in the EU** unless the supervisor / university says otherwise |
| Kling-Foley | V2A | benchmark only | no public weights found | — | — | no |
| **Audeo** (NeurIPS 2020) | V2M (piano: Video2Roll → Roll2Midi) | yes | Google Drive (`Video2RollNet.pth`, Roll2Midi) — link not verifiable from the fetch tool, test with gdown | no LICENSE file | small CNN | **yes, as a second piano zero-shot** (like V2N, on our strips; expect silence) |
| **Foley Music** (ECCV 2020) | V2M (body/hand pose → MIDI, Graph-Transformer) | yes (1 commit, PyTorch 1.4) | **no released checkpoint** (issue "Checkpoint" open since 2022); pose + MIDI training data released (`data_pose_midi.tar`) | no LICENSE file | small | only by **retraining** it on its released MUSIC data, which has an `acoustic_guitar` config; pose extractor not named (likely OpenPose) |
| Multi-Instrumentalist Net (2020) | video → audio/MIDI | no code found | — | — | — | related work only |
| TapToTab (2024) | guitar tabs from video **+ audio** | no code found | — | — | — | related work only (uses audio) |

**No public guitar video → MIDI model with weights exists** (confirms the earlier statement).

**Decided (Luckey, 2026-11-25):** CP13 = ThinkSound + FoleyCrafter (PrismAudio as backup);
HunyuanVideo-Foley only if the EU licence question is cleared. CP14 = Audeo zero-shot (cheap) + Foley Music
retrained on its released acoustic-guitar data (only if it installs and trains in ~1–2 days; otherwise related work).
HunyuanVideo-Foley not used (EU licence exclusion).

---

## CP13 step 2 — ThinkSound and FoleyCrafter on all datasets (2026-11-25/26)

**What ran.** Both models in their own envs (`envs/thinksound.yml`, `envs/foleycrafter.yml`), repos unmodified
(ThinkSound `4e2cfd5`, FoleyCrafter `b4526d1`), seed 42, called through `baselines/v2a_thinksound.py` /
`v2a_foleycrafter.py` by `scripts/30k_run_thinksound.py` / `30l_run_foleycrafter.py`. Same clips, prompts and
pipeline as MMAudio in CP9: generate (no prompt / "solo classical|acoustic|electric guitar") → `30d` (GAPS model,
env `amt`) → `30e` masked to the strip frames (GAPS 74, GuiFiR 32, magcil 23 clips) with the other-video control →
GuiFiR tab recall (`31a_check_guifir_tab`). Runs `outputs/runs/2026-11-26_cp13_v2a_{gaps,guifir,magcil}/`.

- ThinkSound: `thinksound_light.ckpt`, fp16 feature extraction, 24 steps, CFG 5. The chain-of-thought text is a fixed
  sentence (`v2a_thinksound.cot_text`), no LLM. Output 44.1 kHz, `int(duration)` s (magcil bend clips 3.2–3.4 s → 3 s,
  the rest counts as silence). Fast: ~2 s per clip (GAPS 90 clips in 3 min).
- FoleyCrafter: Auffusion + semantic adapter (one averaged CLIP image vector) + temporal adapter (onset detector on
  150 frames → binary mask, ControlNet scale 0.2). 16 kHz mono, 8.0 s. Slow: ~100 s per clip (GAPS 2 × 2.5 h).
- Bug fixes on the way: empty ThinkSound captions must be written as `" "` (pandas reads `''` as NaN); the
  `foleycrafter` install (moviepy needs `decorator<5`) removed `decorator` from `~/.local`, which `guitar2midi`'s
  `mir_eval` had silently used → `decorator` installed into the `guitar2midi` env itself.

**Results** (masked; x / y = no prompt / prompt; chance = another clip's real audio):

| dataset (label) | system | note F1@50 | F1@100 | frame F1 | timing F1 | timing F1, other video | onset r | notes/clip |
|---|---|---|---|---|---|---|---|---|
| GAPS (real MIDI) | real audio (ceiling) | 93.6 | 93.8 | 82.8 | 95.4 | — | 0.90 | 32.8 (ref 32.4) |
| | MMAudio | 3.1 / 3.0 | 5.9 / 5.9 | 10.3 / 10.6 | 35.5 / 35.7 | 25.8 | 0.11 / 0.11 | 34 |
| | **ThinkSound** | 3.0 / 3.4 | 5.9 / 5.7 | 8.2 / 8.1 | **37.6 / 38.8** | 26.4 / 27.4 | **0.16 / 0.18** | 44 |
| | **FoleyCrafter** | 1.0 / 1.4 | 2.2 / 3.1 | 5.1 / 5.6 | 20.4 / 24.8 | 21.3 / 24.2 | 0.00 / 0.01 | 22–27 |
| | chance | 2.1 | 4.0 | 9.8 | 28.1 | | | |
| GuiFiR-Vid (pseudo-GT) | MMAudio | 2.7 / 2.8 | 5.8 / 5.3 | 10.8 / 11.0 | 27.5 / 28.0 | 26.7 | 0.01 / 0.03 | 38 |
| | **ThinkSound** | 3.0 / 3.0 | 5.2 / 5.8 | 8.9 / 10.7 | **35.5 / 35.9** | 24.9 / 25.0 | **0.15 / 0.16** | 47–52 (ref 31.5) |
| | **FoleyCrafter** | 1.0 / 1.1 | 2.0 / 1.5 | 5.1 / 4.3 | 16.2 / 19.8 | 16.3 / 19.4 | −0.01 / −0.02 | 19–21 |
| | chance | 1.6 | 3.5 | 9.4 | 29.3 | | | |
| magcil (pseudo-GT) | MMAudio | 5.9 / 6.6 | 11.2 / 12.6 | 7.0 / 8.4 | 46.8 / 49.9 | 44.0 | 0.07 / 0.08 | 43–47 |
| | **ThinkSound** | 5.9 / 5.1 | 8.6 / 7.6 | 6.1 / 5.9 | 54.7 / 52.0 | 45.5 / 45.0 | 0.04 / 0.03 | 88–92 (ref 50.8) |
| | **FoleyCrafter** | 0.9 / 0.1 | 2.1 / 0.7 | 3.3 / 1.7 | 28.1 / 13.7 | 28.2 / 13.8 | 0.01 / 0.02 | 9–18 |
| | chance | 4.3 | 7.3 | 5.2 | 52.1 | | | |

Matched vs other video (paired Wilcoxon, timing F1 / onset r): ThinkSound GAPS p 2e-5 / 6e-8 (prompt 3e-5 / 2e-8),
GuiFiR p 0.011 / 0.007 (prompt 0.007 / 0.007), magcil p 0.05 / 0.27 (prompt 0.20 / 0.39); FoleyCrafter p ≥ 0.6
everywhere; MMAudio (CP9) only on GAPS.

GuiFiR tab recall (onset, high-E first + capo; reference 69.9 %, chance 3.0 %, MMAudio 6.1 / 5.3 %):
**ThinkSound 5.6 / 5.5 %**, **FoleyCrafter 1.9 / 1.6 %** (median per clip 4.1–4.7 % / 0 %).

**Reading.**
- **No model gets the pitches.** Note F1 stays at chance level for all three V2A models on all three datasets
  (best 3.4 % on GAPS vs chance 2.1 %; ceiling 93.6 %), and tab recall is near chance (≤ 6 % vs 70 % reference).
- **ThinkSound follows the video's timing best**: its pluck times beat the other-video control on GAPS and, unlike
  MMAudio, also on GuiFiR (35.5 vs 25 timing F1, p ≈ 0.01); on magcil (fast electric exercises) not significantly.
  The spectrograms show ThinkSound changing sound where the real chords change (e.g. `SomeoneYouLoved_6_g1` at ~2.1,
  4.3, 6.5 s). It plays more notes than the reference (44 vs 32 GAPS, ~90 vs 51 magcil), which helps timing recall.
  The prompt changes little (as for MMAudio).
- **FoleyCrafter does not follow the video**: matched = other video on every metric (p ≥ 0.6), below chance in note
  F1, fewer notes than the reference, smeared spectrograms. Expected from its design: the visual content enters as
  one averaged CLIP vector (no time), timing only through a coarse on/off mask; Auffusion at 16 kHz.
- So for the thesis: three V2A model families (flow matching MMAudio, MLLM-guided ThinkSound, adapter-on-T2A
  FoleyCrafter) all fail at the notes; the best one gets some rhythm from the video. This is the motivation for a
  visual model that reads the fretboard (V2N trained, CP17 onwards).

Examples: `data/interim/<clips-dir>/examples/*__spectrograms.png` (all systems stacked, reference notes white);
listening files `examples/<clip>__thinksound_*.mp4`, `__foleycrafter_*.mp4` where a real example existed.

**Not done in CP13:** PrismAudio (backup, not needed: ThinkSound already covers the MLLM-guided family);
HunyuanVideo-Foley (EU licence).

**Results table updated early (2026-11-26, Luckey's request):** `30i` now reads the CP13 runs
(`2026-11-26_cp13_v2a_*`, identical numbers for the CP11 systems) and has ThinkSound / FoleyCrafter rows (± prompt)
in every dataset block. The "MMAudio, other video" row is replaced by a star per model (own video better than
another piece's video, paired Wilcoxon p < 0.05; all matched/mismatched means in `tests.csv`). Output
`thesis/tables/baseline_results.tex`, `outputs/runs/2026-11-26_results_table/`. Stars: MMAudio GAPS (note, timing,
onset r); ThinkSound GAPS (note, timing, onset r), GuiFiR (timing, onset r), magcil (note F1 only: 5.9 vs 1.9 with
another video, but chance = 4.3); FoleyCrafter none. CP14–CP17 rows follow in CP18.

---

## CP14 — Audeo zero-shot on all datasets (2026-11-26)

**Weights.** The Drive folder in Audeo's README is gone (404). Issue #4 of `shlizee/Audeo` (April 2025, user
`DragonLiu1995`, likely co-author Xiulong Liu) links `Audeo_dataset.zip` (1.1 GB, Drive id
`1EW8Dj4LRB2aAKgFaPagqXfBCOC5U7Q19`) with `Video2Roll_models/Video2RollNet.pth` and
`Roll2Midi_models/Roll2Midi_model/checkpoint-11.tar` (+ their test data). Extracted to
`~/external/Audeo_weights/Audeo_dataset/`; code `~/external/Audeo` (commit `031dbd7`). Both checkpoints load with
`torch.load(weights_only=True)`. Runs in env `guitar2midi` (needs only torch, numpy, PIL).

**Wrapper** `src/guitar2midi/baselines/audeo.py` (Audeo's network classes, our own inference loop):
stage 1 Video2RollNet (5 grayscale frames resized to 900×100 → 51 keys, MIDI 36–86, roll = sigmoid ≥ 0.4),
stage 2 Roll2MidiNet (U-Net generator on 100-frame pieces, ≥ 0.5); notes = runs of active frames (Audeo's
`Midi_synth`), 25 fps. Deviation: short/odd chunks padded with probability 0 (Audeo pads with logit 0 = 0.5 and
drops a trailing odd chunk).

**Positive control** (`scripts/32a_check_audeo.py`):
- Stage 1 on the 5 example frames Audeo ships (frames 248–252 of WTC B2 No. 1) vs Audeo's own saved logits: max
  difference **0.05** (mean 0.015), same on/off decisions. Needed one fix: Audeo resized with Pillow's *old* default
  filter (nearest; Pillow ≥ 7 uses bicubic). With bicubic the logits differ by up to 1.5.
- Stage 2 on Audeo's saved stage-1 logits of its 3 test pieces, frame F1 vs Audeo's pseudo-GT: roll 0.64 / 0.61 /
  0.55 → Roll2Midi **0.68 / 0.67 / 0.58** (Roll2Midi improves the roll, as in the paper).

**Run** (`scripts/32b_run_audeo.py`) on the same strips as V2N (nut left = low notes left, like the keyboard),
plus two variants: vertical flip (fingers enter from below, as on the piano) and full-string strips (CP12).
Two systems each: `audeo_zeroshot` (full Audeo) and `audeo_roll` (stage 1 only). ~0.3 s per clip.
Evaluation runs `outputs/runs/2026-11-26_cp14_audeo_{gaps,guifir,magcil}/` (masked, other-video control).

| dataset | system | note F1@50 | frame F1 | timing F1 | timing F1, other video | onset r | notes/clip |
|---|---|---|---|---|---|---|---|
| GAPS (real MIDI, 74) | Audeo | 0.3 | 5.4 | 18.9 | 20.9 | −0.04 | 26 (ref 32) |
| | Audeo stage 1 only | 0.7 | 5.6 | 27.4 | 27.6 | −0.04 | 52 |
| | Audeo, flipped / full string | 0.3 / 0.6 | 5.6 / 5.1 | 16.3 / 19.4 | | | 23 / 25 |
| | chance; MMAudio; V2N | 2.1; 3.1; 0.0 | 9.8; 10.3; 0 | 28.1; 35.5; 0 | | | |
| GuiFiR-Vid (pseudo-GT, 32) | Audeo | 0.3 | 7.1 | 12.8 | 12.0 | −0.01 | 16 (ref 32) |
| | Audeo stage 1 only | 0.6 | 7.4 | 14.9 | 15.8 | −0.01 | 23 |
| | chance | 1.6 | 9.4 | 29.3 | | | |
| magcil (pseudo-GT, 23) | Audeo | 0.6 | 2.4 | 29.0 | 31.0 | −0.06 | 30 (ref 51) |
| | Audeo stage 1 only | 2.1 | 2.4 | 47.4 | 44.1 | 0.00 | 66 |
| | chance | 4.3 | 5.2 | 52.1 | | | |

GuiFiR tab recall: Audeo **1.0 %**, stage 1 only 1.1 % (chance 3.0 %, reference 69.9 %).
Own video vs another clip's video: never better on any metric and dataset (all p > 0.05; magcil note F1 even
*lower* with the own video, p = 0.04).

**Reading.**
- Unlike V2N (silence), Audeo outputs confident notes (max key probability median 0.98 per clip), but they are
  **wrong and unrelated to the video**: below chance on note F1 on all three sets, same as with another clip's video.
- The plots (`data/interim/<clips-dir>/plots/audeo/`) show why: a fixed set of keys is switched on for most of the
  clip (horizontal lines), i.e. Audeo reacts to static image columns (frets / strings that look like pressed keys),
  not to the playing. Flipping the strip or using the full-string strip does not change this.
- So the two piano video → MIDI models fail in two different ways (V2N: nothing; Audeo: constant wrong notes);
  neither transfers to guitar without training. Together with CP13: no existing model, video → audio or
  video → MIDI, gets guitar notes from video.

The results table (`30i`) now merges the CP13 and CP14 runs and has an "Audeo zero-shot" row in every block.

**Environment fix (found during CP14).** The `guitar2midi` env had never owned several of its dependencies
(`typing_extensions`, `filelock`, `fsspec`, `requests`, `tqdm`, `pytest`, …): pip had taken them from `~/.local`
at env creation. The `foleycrafter` install removed them there, so torch no longer imported (`decorator` in CP13 was
the first sign). Fixed by installing every missing dependency into the env with `PYTHONNOUSERSITE=1` and the
current versions pinned as constraints (`pip check` now only lists `chumpy`, which is intentionally missing);
21/21 unit tests pass. The other envs (`amt`, `mmaudio`, `v2n`, `thinksound`, `foleycrafter`) only miss packages of
our own package's requirements that they never import (they install it with `--no-deps`).

## CP15 — Foley Music retrained on its own guitar data, run on all datasets (2026-11-26)

**Why retrained.** Foley Music (Gan et al., ECCV 2020: body + hand keypoints → Graph-Transformer → MIDI) has no
released checkpoint, only code (`~/external/Foley-Music`, commit `dcc2638`, left unmodified) and its training data
(`data_pose_midi.tar`: OpenPose keypoints + MIDI of URMP, AtinPiano, MUSIC). We trained it with the authors' code and
config on **their MUSIC acoustic-guitar data only** (never on ours), so it is still zero-shot on our three sets.

**Making the 2020 code run** (env `foleymusic`: Python 3.10, torch 2.1.2, `envs/foleymusic.yml`; all fixes outside
the repo, in `src/guitar2midi/baselines/foley_music_shim/`, put on `PYTHONPATH`):
- `torchpie` (the authors' unpublished helper package) → small stand-in with the used API (config, experiment
  folder, logging, meters, checkpoint saving).
- torch ≥ 2.1 passes `is_causal` to `nn.Transformer`'s encoder/decoder; Foley Music's own encoder/decoder have the
  torch-1.x signature → `foley_torch2_patch.py` restores torch 1.x's `nn.Transformer.forward` (same computation),
  loaded via `sitecustomize.py`.
- `pretty_midi` pinned to 0.2.9 (0.2.10+ rejects `Note(end=None)`, which the MIDI decoder creates); 0.2.9 still uses
  `np.int` (removed in numpy 1.24) → alias `np.int = int` in the same patch (only hit when reading URMP/val MIDI;
  the first violin run and the first val check crashed on it and were rerun).

**Training** (their config, 100 epochs, batch 16, 6 s windows at 22 fps, Adam; ~1 min per epoch on the RTX 4080):
- **MUSIC acoustic guitar** (`outputs/runs/2026-11-26_cp15_foleymusic_acoustic_guitar/`): best validation loss
  **2.62 at epoch 8** (`model_best.pth.tar`, used below); after that the model overfits (training loss keeps
  falling, val loss rises to 6.1 at epoch 100). The paper gives no automatic guitar metric (human study only).
- **Reproduction check, URMP violin** (`…_urmp_violin/`): best validation NLL **1.545 (epoch 9)** vs **1.558 in the
  paper** (Table 1) → our training reproduces the paper's number, so the code, shim and data are set up correctly.

**Keypoints of our clips.** OpenPose (used by the authors) is not installed; we use MMPose whole-body (RTMPose-m +
RTMDet-m, COCO-WholeBody 133 points) mapped to their 65-point layout (BODY_25 + 2 × 20 hand points)
(`src/guitar2midi/baselines/foley_music_pose.py`). Calibrated on 4 of their own MUSIC guitar val videos
(`scripts/33a_calibrate_foley_pose.py`, `outputs/runs/2026-11-26_cp15_pose_calibration/`): coordinates = x/W − 0.5,
y/H − 0.5 (fitted scale 0.99–1.00 on the two clean videos; the other two have letterbox/crop differences), their
frame i = video time (i − 2)/22 s, points below score 0.7 set to (0, 0, 0) as in their data. Our points lie within
2–5 % (body) and 2–11 % (hands) of the neck–hip distance of theirs on the clean videos.
Our clips (`scripts/33b_extract_clip_pose.py` → `<clips-dir>/pose_body65/`, same 74 / 32 / 23 clips as the strips):
detected share body 32 / 7 / 26 %, hands 74–86 % (GAPS / GuiFiR / magcil; body low because legs and hips are out
of frame in close shots). Check sheet `<clips-dir>/plots/pose_body65_sheet.jpg`.

**Does the trained model use the pose?** (`scripts/33e_foley_val_nll.py`, `outputs/runs/2026-11-26_cp15_foleymusic_val_nll/`):
teacher-forced NLL per MIDI event on their own guitar val windows, with their keypoints vs keypoints of another video:

| model | windows | their keypoints | our keypoints | other video's keypoints | own < other |
|---|---|---|---|---|---|
| guitar, best (epoch 8) | 80 (4 videos with ours) | 2.629 | 2.635 | 2.635 | 40 %, p = 0.41 |
| guitar, last (epoch 100) | 80 | 6.197 | 6.074 | 6.142 | 45 %, p = 0.25 |
| guitar, best | all 353 (9 videos) | 2.657 | | 2.645 | 38 % (other video *better*, p = 8e-7) |
| violin, best | all 110 (4 videos) | 1.543 | | 1.547 | 55 %, p = 0.68 |

So the guitar model does **not** use the video even on its own data: it is a music language model that ignores
the keypoints. Our keypoints vs theirs make no practical difference (2.635 vs 2.629). **The violin model, which
reproduces the paper's NLL, ignores the keypoints just as much** (1.543 vs 1.547): the paper's NLL level is reached
without using the video, so the reported NLL does not show that the pose is used (the paper has no
mismatched-pose control; with our retraining of the released code and data we cannot confirm that it is).

**Inference on our clips** (`src/guitar2midi/baselines/foley_music.py`, `scripts/33c_run_foley_music.py`): 6 s windows
[0, 6) and [L − 6, L) (notes < 6 s from the first, the rest from the second), beam search 5, max 512 events, as in the
authors' test script; ~20 s per clip. Scored with `30e` (masked, other-video control), runs
`outputs/runs/2026-11-26_cp15_foleymusic_{gaps,guifir,magcil}/`:

| dataset | note F1@50 | with other video | frame F1 | timing F1 | onset r | notes/clip | chance F1@50 |
|---|---|---|---|---|---|---|---|
| GAPS (real MIDI, 74) | 2.2 | 2.5 (p = 0.64) | 8.4 | 27.0 | 0.00 | 24 (ref 32) | 2.1 |
| GuiFiR-Vid (pseudo-GT, 32) | 3.1 | 2.2 (p = 0.23) | 5.3 | 33.4 | 0.01 | 34 (ref 32) | 1.6 |
| magcil (pseudo-GT, 23) | 0.8 | 0.8 (p = 0.72) | 2.5 | 36.4 | −0.01 | 27 (ref 51) | 4.3 |

GuiFiR tab recall **5.3 %** (with another clip's video 5.0 %; chance 3.0 %, reference 69.9 %).

**Reading.**
- At chance on every set, never better with the clip's own video than with another clip's (no metric, no set).
- The output is nearly one note repeated: median 2 distinct pitches per clip, 28 / 74 GAPS clips a single pitch;
  E4 (64) is 79 % of all GAPS notes, C#4/D4 (61/62) 91 % of the GuiFiR notes. The slightly higher GuiFiR note F1 and
  tab recall come from this fixed pitch habit (C#/D are common in the pop keys there; same with another video), not
  from the video.
- Same as the val-loss check: the model learned the pitch/rhythm statistics of the MUSIC guitar MIDI, not a
  keypoint → note mapping. Since the violin model (paper-level NLL) does the same, this is not only our guitar data
  (small: 244 batches of 16 windows per epoch, 9 val videos; audio-transcribed MIDI) or our keypoints: with the
  released code, data and config, the decoder learns the MIDI statistics and the pose encoder is not used.
  Caveat: we could not run the authors' own weights (none released), so this is our retraining.
- Third video → MIDI baseline, third failure mode: V2N silence, Audeo constant wrong keys, Foley Music a fixed
  pitch pattern independent of the video.

Results table (`30i`): "Foley Music (retrained)" row in every block (merged from the cp15 runs).

## CP16 step 16a — LoRA training windows, split and MMAudio features (2026-11-26)

Plan: `docs/notes/2026-11-26_cp16_mmaudio_lora_plan.md`. Scripts `34a_make_lora_windows.py` (env guitar2midi),
`34b_extract_lora_features.py` and `34c_check_lora_features.py` (env mmaudio; `34c --plot` in guitar2midi), module
`guitar2midi.baselines.mmaudio_lora`. Output in `data/processed/mmaudio_lora/` (gitignored).

**Windows and split (`34a`).** GAPS **train** split only, the 267 pieces with a video (14.71 h). 8 s windows every
8 s inside the video. Windows with < 3 GAPS notes are dropped (intros, talking, applause): 270 windows.
Validation = whole performers drawn at random (seed 0; only performers with ≤ 3 pieces, so one prolific player
cannot fill it) until ≥ 10 % of the pieces.

| part | pieces | performers | windows kept | hours | notes / window (median) |
|---|---|---|---|---|---|
| train | 239 | 163 | 5,630 | 12.51 | 38 |
| val | 28 | 20 | 586 | 1.30 | 31 |

No performer in both parts. Largest performers in train: Edson Lopes 421 windows, John Williams 133, Ana Vidovic 124.

**Leakage check.** GAPS splits are by piece, not by performer: **12 of the 27 test performers also play in GAPS
train, covering 15 of the 30 test pieces** (incl. Edson Lopes, the largest train performer). Decision: keep the
test set and the training data unchanged (as planned), report it, and in 16d report GAPS test separately for seen
and unseen performers (does LoRA learn the player's sound/room rather than the notes?).

**Features (`34b`).** Per window, MMAudio's own conditioning features and audio target, computed exactly as at
generation (CP4/CP9) and as in MMAudio's training data: CLIP (64, 1024), Synchformer (192, 768), VAE latent
mean/std (345, 40) of the mp4's own audio track (mono, 44.1 kHz, 353,280 samples; no loudness normalisation), plus
the text features of "solo classical guitar" once. 6,216 windows (all kept ones, none skipped), 267 videos,
162 min, 3.2 GB (clip/sync fp16), no non-finite values. Window loudness (rms) median −21.9 dB, 1–99 % −37.5 to
−13.1 dB.

Decisions and why:
- **Audio = the mp4's own track**, not the GAPS wav: MMAudio's recipe, and in sync with the frames by construction
  (the GAPS wav lags the video by 0–49 ms ≈ 1 Synchformer frame; unshifted it would teach a timing offset).
- **Frames: every window is cut like the eval clips** (`clips.cut_video`, ffmpeg `fps=25`, x264 CRF 18) and read
  with MMAudio's `load_video`. A first version read the frames in one pass with our own reader: CLIP features
  matched (cosine 0.998) but Synchformer only 0.83–0.90, because frame picking differs by ~1 frame (float rounding
  in MMAudio's frame selection, ffmpeg cut timing) and Synchformer is sensitive to that. With the eval-identical
  path: cosine 1.000 for both (checked on 001_mvswc against a fresh eval-style clip).
- **Cuts are 8.2 s**: an 8.0 s cut gives `load_video` 199 of the 200 Synchformer frames it needs for 8 s.
  Side finding: the CP4/CP9 eval clips (8.0 s) therefore ran with 63 CLIP / 199 sync frames, i.e. MMAudio
  generated 7.96 s. Harmless for those results (masked evaluation on the generated length), noted for 16d.
- **Precision:** CLIP and Synchformer in bf16 as at generation; VAE encoder in fp32 (its STFT does not run in bf16).

**Check (`34c`, `outputs/runs/2026-11-26_cp16_features_check/check_sheet.png`).** The stored latent mean decoded
back to sound (VAE decoder + BigVGAN vocoder) vs the real audio of 4 windows (train loud / median / quiet, val
median): spectrograms nearly identical, GAPS notes on the harmonics, loudness-envelope correlation 0.91 / 0.92 /
0.86 / 0.94 (quiet window lowest: noise floor). So the training target is the real guitar audio of that window,
in sync with the video features.

## CP16 step 16b — LoRA wrapper and 8-clip sanity run (2026-11-26)

Code: `guitar2midi.baselines.lora` (own LoRA, ~100 lines: `LoRALinear`, `LoRAConv1d`, `add_lora`, `merge_lora`,
save/load), `mmaudio_lora.LoRATrainer` + `load_features`, `scripts/34d_train_lora.py` (env mmaudio),
`scripts/34e_plot_lora_curves.py` (env guitar2midi).

**Where the adapters sit.** Most of MMAudio's projections are not linear layers but 1-D convolutions with kernel 3
(`ChannelLastConv1d`: the attention output `linear1` and the MLP `ffn.w1/w2/w3` in the latent and clip streams and in
all 14 fused blocks); only the text stream uses `nn.Linear`. So the wrapper handles both: for a convolution, A is a
kernel-3 conv in → r and B a 1×1 conv r → out (the usual LoRA form for convolutions, as in `peft`). Targets in all
21 blocks: `attn.qkv`, `linear1`, `ffn.w1/w2/w3` = **167 layers, 12.96 M trainable numbers = 1.26 % of the 1,030.6 M**
(plan estimate 15–20 M). Not adapted: `adaLN_modulation` (time/condition modulation), input projections, the learned
empty-video/empty-text features (MMAudio trains those; here frozen).

**Training step** = MMAudio's `train_fn` / settings from its `train_config.yaml` + `base_config.yaml`: latent
x1 = mean + std·noise, normalised; t = sigmoid(N(0, 1)); x_t = (1−t)·x0 + t·x1; loss = ‖v_pred − (x1 − x0)‖²; video
and text each replaced by the empty features with p = 0.1; AdamW betas 0.9/0.95, eps 1e-6, weight decay 1e-6,
grad-norm clip 1.0, bf16 autocast on fp32 weights, linear warm-up (MMAudio: 1,000 steps for training from scratch;
ours 200). Run B (`--no-video`): video features always the empty ones.
**Validation loss** with fixed noise / t draws (same every time → comparable points) and no condition dropout, three
ways: own video, a fixed window of **another piece** (the other-video control of the evaluation), blank video.
Cost: 9.6 GB GPU, 0.24 s per step of batch 8 → a 6,000-step run ≈ 25 min + validation (plan guessed 2–3 h).
Adapter file 52 MB (fp32).

**Checks.**
- Merge: folding the adapters into the base weights (`merge_lora`, needed for generation in 16d) gives the same val
  loss (0.56858 → 0.56853, max per-window diff 0.0002 = bf16 rounding).
- Sanity run, 8 windows from 8 random train pieces (seed 0), train = val, 400 steps, batch 8
  (`outputs/runs/2026-11-26_cp16_lora_sanity{,_lr1e-3}/`, `curves.png`):

| lr | val loss own video, step 0 → 400 | another piece's video | blank video |
|---|---|---|---|
| 1e-4 (plan) | 0.700 → 0.569 (−19 %, still falling) | 0.711 → 0.626 | 0.697 → 0.595 |
| 1e-3 | 0.700 → **0.086** (−88 %) | 0.711 → 0.271 | 0.697 → 0.136 |

  The setup can memorise: with lr 1e-3 the loss on the 8 clips drops by 88 %. With the planned lr 1e-4 it learns
  steadily but slowly (8 clips, 400 steps); the real runs have 6,000 steps on 5,630 windows, so lr 1e-4 stays the
  start value. Own video < blank < another piece's video: the adapters use the video to tell which clip's audio to
  produce (a wrong video now misleads). Blank also drops because the noisy latent x_t itself reveals which of the
  8 clips it is at high t.
- Side finding (zero-shot, step 0): on these 8 windows MMAudio's loss is *lower* with a blank video (0.697) than
  with the right one (0.700): the original model gets nothing useful for the audio out of our guitar videos.
  Checked on the full validation part in 16c (step 0 of run A).

## CP16 step 16c — LoRA runs A (video + text) and B (video blanked) (2026-11-26)

Runs `outputs/runs/2026-11-26_cp16_lora_{A,B}/` (`34d`, plan settings: rank 16, lr 1e-4, 200 warm-up steps,
batch 8, 6,000 steps = 8.5 epochs over the 5,630 train windows; 25 min each). Curves:
`outputs/runs/2026-11-26_cp16_lora_A/curves_A_B.png` (`34e`). Per-window comparison on the 586 validation windows
(unseen performers, fixed noise draws): `scripts/34f_compare_lora_val.py` → `outputs/runs/2026-11-26_cp16_lora_val_compare/`.

**Curves.** Both runs: validation loss drops in the first ~1,000 steps, then flattens; no overfitting (train ≈ val,
validation still at its lowest at the end: best step A 6,000, B 5,000). LoRA at lr 1e-4 found a small, stable change
and stopped there.

| model | own video | another piece's video | blank video |
|---|---|---|---|
| MMAudio zero-shot | 0.6342 | 0.6534 | 0.6366 |
| LoRA A (video + text) | **0.6151** | 0.6363 | 0.6228 |
| LoRA B (video blanked in training) | 0.6180 | 0.6367 | 0.6222 |

Paired per-window tests (Wilcoxon):
- A own vs zero-shot own: −0.019 (lower on 99 % of windows). B vs zero-shot, both blank: −0.014 (97 %).
  → **about three quarters of A's gain is also reached without the video** (B): "sounds like GAPS guitar audio".
- A own vs B blank: −0.007, p = 5e-7, but lower on only 49.5 % of windows: **10 % of the windows give 70 % of the
  gain**, median difference 0.000; not related to notes per window (Spearman 0.05) or loudness (0.03).
- How much A uses the video: own − blank gap −0.0077 (zero-shot −0.0024; the gap grew on 88 % of windows,
  p < 1e-10); own − other-piece gap −0.021 (zero-shot −0.019; grew slightly, p = 4e-10).
- Correction of the 16b side finding: on all 586 windows zero-shot MMAudio is slightly better with the right video
  than blank (−0.0024, p = 0.02) and clearly better than with another piece's video (−0.019): the video carries
  some information for the audio (likely timing/loudness/scene), but only a little.

Loss numbers do not say whether the **notes** are right (the loss also scores timbre, room, noise). That is 16d.

**Generation check** (5 GAPS test clips, seed 42, `30c --lora … --tag`; spectrograms
`data/interim/baseline_clips/examples/{019_Vpswc_c1,027_Zpswc_c1}__spectrograms_cp16.png`): A sounds like plucked
guitar with the same event timing as zero-shot (e.g. the gap at 3.2 s in 027_Zpswc_c1 in all video-conditioned
versions) and more bass energy; the pitches still do not follow the GT notes visibly. Generation with merged
adapters is as fast as zero-shot (~3 s per clip).
**B blank at generation produces the same audio for every clip** (no video input, same seed, same length: 5/5
identical files). As a system it is "guitar sound from text only" (a learned prior); its note F1 can only be chance
level. B's adapters can also be run *with* the video (val loss 0.6180, between A and B blank): that variant
("guitar-sound adaptation + MMAudio's original video use") is the fairer control for "did training on paired video
add anything", so 16d evaluates both B variants.

Code: `MMAudioGenerator(lora=…, no_video=…)` (adapters merged in fp32, then bf16), `30c --lora --tag --no-video`
(systems `mmaudio_<tag>_{noprompt,prompt}`), `30c_plot_spectrograms --systems --suffix`.

## CP16 step 16d — Evaluation of the LoRA models on all three sets (2026-11-27)

Pipeline `outputs/logs/cp16_pipeline.sh` (log `outputs/logs/2026-11-27_cp16_pipeline.log`, 42 min): generate with
`30c --lora … --tag` (seed 42, 25 steps, CFG 4.5, ± prompt "solo classical / acoustic / electric guitar") for
- **A** = run A adapters, with video (`mmaudio_loraA_*`),
- **B (+video)** = run B adapters (trained with the video blanked), generated *with* the video (`mmaudio_loraB_*`),
- **B no video** = run B adapters, generated with the empty video, as trained (`mmaudio_loraBblank_*`),
then `30d` → `30e` masked with the other-video control → GuiFiR tab recall; runs `2026-11-27_cp16_lora_{gaps,guifir,magcil}`.
Paired comparisons and GAPS seen/unseen split: `scripts/34g_compare_lora_eval.py` →
`outputs/runs/2026-11-27_cp16_lora_compare/summary.md`. Spectrograms: `<clips-dir>/examples/*__spectrograms_cp16.png`.

Note F1@50 (no prompt / prompt), masked clips:

| system | GAPS (74, real MIDI) | GuiFiR-Vid (32) | magcil (23) |
|---|---|---|---|
| MMAudio zero-shot | 3.1 / 3.0 | 2.7 / 2.8 | 5.9 / 6.6 |
| + LoRA A | 3.2 / 3.3 | 3.2 / 3.6 | 6.1 / 6.1 |
| + LoRA B (+video) | 3.3 / 3.3 | 2.2 / 2.7 | 6.0 / 6.6 |
| + LoRA B no video | 0.0 / 2.5 | 0.0 / 3.1 | 0.0 / 0.0 |
| chance (real audio of another piece) | 2.1 | 1.6 | 4.3 |
| real audio (ceiling) | 93.6 | ref. | ref. |

GuiFiR tab recall (no prompt / prompt): zero-shot 6.1 / 5.3, A 6.6 / 7.7, B (+video) 6.6 / 7.1, B no video
0.0 / 18.3 (chance 3.0, reference 69.9).

**Reading.**
- **No gain in notes.** A vs zero-shot on GAPS: +0.1 / +0.3 points note F1, p = 0.78 / 0.69 (A better on only ~35 %
  of clips); A vs B (+video) p ≥ 0.8; timing F1 unchanged (35.4 vs 35.5). All LoRA rows stay within ~1 point of
  chance, like zero-shot. magcil: no change (p ≥ 0.28).
- **Seen vs unseen GAPS performers** (12 of 27 test performers in GAPS train; 36 vs 38 clips): A 3.6 vs zero-shot 3.3
  on seen (p = 0.87), 2.9 vs 2.9 on unseen. Chroma and frame F1 a bit higher on seen performers (chroma 0.237 vs
  0.218, frame F1 12.9 vs 11.2, no prompt), not on unseen: at most a hint of "learned that player's sound", no notes.
- **GuiFiR-Vid** is the only set with something: A beats zero-shot on timing F1 (31.7 vs 27.5, p = 0.014, no prompt)
  and B (+video) on note F1 (3.2 vs 2.2, p = 0.04, no prompt only); tab recall 6.6 / 7.7 vs 6.1 / 5.3. Single tests
  among many (~30 per set), effect ~1 note-F1 point, pseudo-GT: weak evidence at most; not on GAPS, where the
  training data came from.
- The other-video control: A is better with its own video than with another piece's on GAPS (note F1 3.2 vs 2.1,
  p = 0.03; timing 35.4 vs 26.9) — as zero-shot MMAudio already was (3.1 vs 1.6). The LoRA did not add a
  video → note link that zero-shot lacks.
- **B no video** gives one fixed audio per prompt (same for every clip): without prompt it is silence (0 notes; with
  neither video nor text the model was trained to output "nothing particular"), with "solo classical/acoustic
  guitar" a dense strum (115 / 217 notes per clip), whose many notes give the high timing F1 / tab recall by
  density alone; with "solo electric guitar" (magcil) silence again (B learned only classical GAPS audio for that
  text). A prior, not a transcription: shown as the control row, not interpreted.
- **Answer to the CP16 question** ("right notes, or only sounds more like a classical guitar?"): **only the sound.**
  The validation loss improved (16c, three quarters of it also without video), the spectrograms look more like GAPS
  recordings, but the notes in the generated audio are as wrong as before. The flow-matching loss rewards matching
  timbre/room/loudness over the whole 8 s, and 12.5 h of video is far too little to learn finger → pitch through
  CLIP (8 fps, 384² whole frame) and Synchformer (224² centre crop) features that barely resolve the fretboard.
- Spectrograms (`019_Vpswc_c1`, `027_Zpswc_c1`, …): A/B look like plucked guitar with the zero-shot timing; pitches
  do not follow the GT notes.

**Results table** (`30i`): rows "MMAudio + LoRA A (video)", "+ LoRA A (+ prompt)", "+ LoRA B (+ prompt)",
"+ LoRA B, no video" in every block (merged from the cp16 runs). Side effect: the cp16 runs also scored
"MMAudio (+ prompt)" against another piece's video, so that row now has the significance test too (caption note
"not tested" removed): MMAudio + prompt is better with its own video on GAPS (note F1, timing, onset r), GuiFiR
(note F1 2.8 vs 1.2, p = 0.014) and magcil (6.6 vs 2.7, p = 0.02); MMAudio without prompt on GuiFiR / magcil stays
n.s. Small effects at chance level, but the earlier wording "beats a mismatched video only on GAPS" holds for the
no-prompt row only.

## CP17 step 17a — Shots of the GAPS train/val videos and frames to click (2026-11-27)

**Plan approved** (Luckey, Nov 27): `docs/notes/2026-11-27_cp17_v2n_guitar_plan.md` (supersedes the Nov 24 draft).
V2N's own `Transcriber_OnsetFrame` (onset + frame heads only, 88 outputs), same performer split as CP16
(239 train / 28 val pieces, so CP16 and CP17 see exactly the same training pieces), runs A piano-init → D
full-string strips → B ConvNeXt ImageNet → C scratch, ~20k steps each.

Checked in the V2N code before starting: `Transcriber_OnsetFrame` exists and its layer names (`proj`, `backbone`,
`onset_head`, `frame_head`) match the piano checkpoint, so A/D can start from the piano weights (offset/velocity
heads dropped). V2N's `train.py` can only *resume* a run, not start from other weights → our wrapper loads them.

**Why shots and several clicks per video.** The tracker (CP5) follows the clicked corners only inside one camera
shot; after a cut the fretboard is somewhere else. Many GAPS videos are multi-camera edits, so one click per video
would lose most of an edited video. Luckey's choice: click the longest shots until ≥ 70 % of the video is covered,
at most 5 shots per video, shots ≥ 2 s (a V2N record needs ≥ 1 s; 2 s leaves room for context).

**Cut detection on whole performances.** CP5's `detect_cuts` keeps every frame in memory (fine for 8 s, ~20 GB
for a 5-minute 720p video). New `video.detect_cuts_file`: the same rule, but the video is streamed through
ffmpeg as 160×90 thumbnails at 25 fps. Check: identical cuts to CP5 on 12 eval clips (8 with cuts, 4 without).
`scripts/35a_prepare_train_click_frames.py` (all 267 videos in ~3 min, 8 processes).

**Result** (`data/interim/v2n_train/shots.{json,csv}`):

| | value |
|---|---|
| videos (train + val) | 267 (14.71 h) |
| single-shot videos | 47 |
| cuts per video | median 6, max 204 (`095_Tf1wc`, partly false cuts from zoom/flicker → only lowers its coverage) |
| shots to click | **652** (train 601, val 51); per video 1: 138, 2: 31, 3: 13, 4: 12, 5: 73 |
| covered by chosen shots | 11.27 h = **77 %**; 60 videos below 70 % (heavy edits: many short shots) |

Contact sheets: `data/interim/v2n_train/click_frames_sample.jpg` (24 random click frames: mostly medium/wide
front views, some close-ups; a few title/end cards, e.g. `299_3pswc__s3` → skip with `s`). Cut check: the cuts of
`049_Fc1wc` / `039_Mc1wc` are real face ↔ hand edits.

**Next (Luckey):** click the 652 frames (`01b_annotate_corners.py`, command in the `35a` docstring; `p` pastes the
previous shot's clicks for a repeated camera angle, `s` skips shots without a usable fretboard). Then 17b.

## CP17 steps 17b + 17c — Training strips/labels pipeline and V2N training wrapper (2026-11-27)

Built and tested before Luckey's train clicks exist, on two GAPS **test** pieces (019_Vpswc, 027_Zpswc; their CP5
eval clicks mapped to full-video frames). All dev output went to a scratch folder and is not training data; the
real 17b run uses only `gaps_train.jsonl`.

### 17b — strips and labels (`baselines/v2n_data.py`, `scripts/35b_make_train_strips.py`)

Per piece: sync lag measured at 20 / 50 / 80 % of the piece (019: 13.1 ms, 027: 36.3 ms = the CP2 values), both
strip versions from the same tracking (fretboard = CP5 nut → fret 20, full = CP12 nut → bridge), JPEG q95 (V2N's
setting) into one HDF5 per piece and version; labels per record as V2N TSV (velocity dummy 64) + a GT MIDI for
V2N's eval callback. Per split one small HDF5 of **external links** to the piece files, so V2N's dataset sees a
single file and a crash only loses one piece (35b resumes). Records = runs of tracked frames ≥ 2 s inside a
clicked shot. Disk estimate ~28 GB per strip version (27 KB / frame).

**Why a new tracker.** The CP5 tracker (frame-to-frame optical flow) was checked on 8 s clips; on whole shots it
fails. First dev drift sheet: in 027 the quad slid off the neck onto the arm/body within ~10 s after the click
(slow camera zoom), in 019 (slideshow edit with dissolves and picture-in-picture inside one "shot") it followed
into other scenes. Training on such strips would teach the model arms and backgrounds.

New `fretboard_tracking.track_corners_keyframe`: every frame is matched **directly to the clicked frame** (SIFT
features inside the guitar region headstock → bridge, ratio test, RANSAC homography, ≥ 25 inliers, convex quad,
neck length 0.5–2× the click, no jump > 8 % of the neck between frames). Errors cannot add up; a frame that does
not look like the clicked view is rejected (left out) instead of keeping the last corners. Tracking runs on frames
scaled to ≤ 640 px (a shot can be 14 min; 1280 px gave hardly more matches at 10× the time).

**Measured against manual clicks** (`35b_check_long_tracking.py`): GAPS test pieces have up to 3 eval clicks at
different times; when two fall in the same shot, track from one to the other and compare with the manual click
(error = mean corner distance in % of the neck length; includes the click noise of two manual clicks).
Result: 20 directed pairs from 6 pieces, span median 50 s, max 145 s. The run was then killed by the
out-of-memory killer on the 7th piece (the script keeps all frames between a piece's first and last click in
RAM, 26 GB there), so `pairs.csv`/`summary.txt` were not written; the numbers below are from the per-pair lines
in `outputs/logs/cp17_long_tracking.log` and are taken as final (the trend is clear, no rerun):

| tracker | target frame measured | median | p90 | max | pairs > 10 % |
|---|---|---|---|---|---|
| CP5 frame-to-frame | 20 / 20 (always gives corners) | 17.1 % | 46.8 % | 260 % | 17 |
| keyframe (CP17) | 12 / 20 (8 rejected) | 1.9 % | 6.4 % | 6.7 % | 0 |

So the keyframe tracker is either right or says it does not know — the property training data needs.

**Moving reference tried and rejected.** Coverage is the price: in 027 the camera zooms out to half the guitar
size within 10 s of the click, and only 29–40 % of the shot matches the clicked view. Letting an accepted frame
become the new reference when matches get weak gave 100 % "tracked" — but after the zoom the quad sat *beside* the
guitar (the new reference had picked up the guitar wall in the background): confidently wrong, the worst case.
Kept off (`promote=None`). Instead **a second click round**: `35b` stores every stretch ≥ 10 s of a clicked shot
without records, `35a --round2` exports one frame per stretch (`<piece>__s<k>g<j>`), Luckey clicks those, 35b
reruns for those pieces. A click is cheap; a wrong strip is not.

Dev drift sheet with the keyframe tracker: quad on the neck in every sampled frame. Remaining weakness: dissolves
— while two shots are blended (~1 s) the quad stays on the right guitar but the strip is double-exposed; only at a
few record edges, accepted.

Checks: `tests/test_v2n_data.py` (env v2n) — run splitting, note shift with the sync lag, our TSV through V2N's own
`LinearLabeler` (onset at frame 10 = 1.0, neighbours 0.5, note started before the record kept), and an HDF5 with
external links read by V2N's own `VPTDataset` (shapes (25, 144, 800) / (25, 88), pixel values, labels). 4 / 4 pass.

### 17c — training wrapper (`scripts/35c_train_v2n.py`, `configs/model/v2n_guitar/base.yaml`)

V2N's own `train.py` / HF Trainer, model and data code; V2N repo unmodified. Config = V2N `oofv_1s` + our overrides
(onset + frame model, loss weights onset 2 / frame 1, 20k steps, no wandb) + run preset A/B/C/D. V2N's trainer can
only *resume* a run, so for the piano init its `build_model` is wrapped: the model is built as usual, then the
released PianoVAM weights are loaded.

- **Load check:** all 193 weights of `Transcriber_OnsetFrame` (24.9 M parameters) come from the piano checkpoint;
  only the offset and velocity heads are dropped. Run B (ConvNeXt-T, ImageNet-22k) builds (41 M).
- **Memory:** V2N's batch 16 does not fit the 16 GB RTX 4080 (each 1 s sample = 25 frames × a 5-frame window =
  125 strip images through the ResNet stem). → batch 8 with **gradient accumulation 2**: two half-batches whose
  gradients are added before one weight update = the same effective batch 16 as V2N. Peak 15.8 GB with
  `torch.compile`.
- **Best checkpoint** by validation **note onset F1** (`eval_note/f1`, V2N's own eval callback, 50 ms), not loss,
  because that is the thesis metric (V2N reports the final checkpoint). The callback only logged to wandb (off), so
  a small extra callback writes its metrics to `eval_metrics.jsonl`.
- **Overfit check** (train = validate on one dev record, no augmentation, 300 steps, 3.4 min): val note F1
  0.82 → 0.89 → 0.90 at steps 100 / 200 / 300, frame F1 0.95; loss 0.116 → 0.008. The pipeline can learn, and the
  labels are aligned with the strips (a sync error of 1–2 frames would keep F1 far below this at 50 ms).
- **Inference wrapper** (`V2NTranscriber(model_config=…)`, `30g --config`): loads the trained run; on the whole
  dev record 94 predicted vs 95 GT notes, onset F1 0.83. With the piano model it gives the same outputs as before
  (max diff 0.0 between the old and the new code path; ≤ 5e-6 vs the saved CP6 probabilities).
- **Env:** `v2n` needed `accelerate` and `transformers<5` (V2N's `train.py` passes `warmup_ratio`, removed in 5.x);
  `h5py` added to `guitar2midi`.

### 17b — run on all clicked pieces (Nov 29)

Clicks: 652 shots, 498 clicked, 154 skipped (no usable fretboard view) → `gaps_train.jsonl`, 240 pieces with at
least one clicked shot.

`35b` (3 workers): the first run was killed by the out-of-memory killer after 50 pieces (one worker at 23 GB).
Cause: `064_sV1wc` films the neck steeply foreshortened; on one accepted frame the bridge extension of
`guitar_quad` (x up to 1.46 in template units) crossed the vanishing line, so the quad corners landed ~29,000 px
outside the frame and `neck_mask` built a 43k × 43k px dilation kernel. Fix in `neck_mask`: if the dilation radius
is ≥ the image diagonal, return the whole frame (that is what the dilation gives anyway); identical masks on 200
random normal quads, so the 50 finished pieces stay valid. 064_sV1wc then peaks at 0.9 GB (was > 15 GB +
`bad_alloc`). Rerun resumed the other 217 pieces.

| split | pieces | records | hours | note onsets | lost (bridged) frames |
|---|---|---|---|---|---|
| train | 210 | 849 | 5.58 | 98,792 | 14,047 |
| valid | 24 | 84 | 0.62 | 8,793 | 1,108 |

- 495 clicked shots = 8.97 h, of which 6.20 h became records (69 %); tracked share per shot median 0.93, < 0.5 in
  109 shots, < 0.1 in 13.
- 33 pieces without records: 27 all shots skipped; 3 sync failed (`055_cV1wc` −1.7 s, `228_Q41wc` −3.8 s,
  `289_fY1wc` −5.5 s: the wide search finds no consistent lag; 055 and 289 are known short videos), left out;
  3 tracking failed on every shot (`122_YD1wc`, `135_jD1wc`, `392_Pk1wc`; all get round-2 frames).
- Drift sheet (8 longest records): quad on the neck throughout.

Round 2 (`35a --round2`): 254 uncovered stretches ≥ 10 s (2.26 h, median 20 s, max 598 s) in 99 pieces → 254 frames
`<piece>__s<k>g<j>`. Would bring the data to ~8.5 h. **The first round-2 click session (Nov 29/30) was lost:** the
server received no save (no progress lines, jsonl unchanged); most likely a stale browser tab from round 1 after the
server restart. Tool restarted and checked (serves frame 1/254); clicks to be redone, first saves checked early.

**Round 2 redone (Nov 30):** 254 saved (187 clicked, 67 skipped); checks: no duplicates or missing frames, all
corner sets valid, nut clicks inside the frame, none pasted from the shot's round-1 click or the previous frame,
16 random frames drawn with their grid: all on the neck.

`35b --redo --pieces <the 99>` (~35 min). Bug found on the way: with `--pieces` the final collection step rebuilt
`records.csv`, `summary.txt` and the per-split master HDF5 from the listed pieces only, which would have dropped
the other 168 pieces from training. Fixed (collect over all finished pieces); index rebuilt by a plain `35b` run
(nothing to process), both master files checked: 1,050 train / 115 valid records each.

| split | pieces | records | hours | note onsets | lost (bridged) frames |
|---|---|---|---|---|---|
| train | 211 | 1,050 | 6.35 | 113,005 | 16,464 |
| valid | 24 | 115 | 0.71 | 9,942 | 1,408 |

Round 2 added 0.86 h of the 2.26 h targeted (67 frames skipped, some stretches still not trackable from the new
click). 32 pieces without records (27 all shots skipped, 3 sync failed, `135_jD1wc` / `392_Pk1wc` tracking failed;
`122_YD1wc` recovered). The coverage stats in the meta files now count round-2 frames as extra shots overlapping
their parent shot, so "uncovered" (3.05 h) is likely inflated; not checked. No round 3: well under 1 h to gain,
7.06 h is already ~4× PianoVAM.

### 17d — run A: piano init, fretboard strips (Nov 30)

Two fixes before the first step:
- 2 records have no sounding note (`290_MY1wc_s0_r0` = 17.6 s silent intro, `157_XM1wc_s0g0_r0` 2.6 s): their TSV
  is only the header and V2N's labeler (`np.loadtxt`) crashes. 35b now leaves records with `n_notes == 0` out of
  the index (strips stay in the piece files) → train 1,048 records / 6.34 h.
- V2N's `data/augment.py` is written for AlbumentationsX and calls `A.Compose(..., telemetry=False)`; plain
  albumentations stops at 2.0.8 on PyPI and has no telemetry. `35c` patches `Compose.__init__` to drop the keyword
  (module level, so dataloader workers get it; V2N repo unmodified). Checked on a clip of 25 identical frames with
  brightness / rotation / erasing at p = 1: all 25 output frames identical in 20/20 trials, all changed; noise and
  float-input paths run. (The 17c overfit check ran without augmentation, so this path was new.) Not switched to
  AlbumentationsX: AGPL.

Run: 20k optimiser steps (batch 8 × accumulation 2), 2.9 steps/s, 2.4 h, eval every 500 steps (13 s each), 0.59 epochs.
3 of 125,173 label notes are MIDI 109 (outside 88 keys), skipped by V2N's labeler.

| step | val note F1@50 | P | R | val frame F1 | val loss |
|---|---|---|---|---|---|
| 500–7,000 | 0.0 | 0.0 | 0.0 | 0.0 | 0.108–0.112 |
| 10,000 | 0.1 % | 1.7 % | 0.1 % | 0.4 % | 0.109 |
| 15,000 | 0.7 % | 6.7 % | 0.4 % | 2.5 % | 0.116 |
| **18,000 (best)** | **1.3 %** | 9.8 % | 0.7 % | 2.6 % | 0.116 |
| 20,000 | 0.9 % | 7.4 % | 0.5 % | 2.4 % | 0.116 |

Prior check: a model that ignores the video and predicts each pitch's training frequency has BCE frame 0.0884,
onset ≈ 0.0238 (2.18 notes sound per frame). Up to step ~1.8k the training loss was exactly that (0.0878 / 0.0229),
i.e. the model only learned the pitch prior. Later the **training** frame loss fell to 0.039, while the **validation**
frame loss stayed at 0.094 (≥ the prior) and the val loss rose from ~11k: the model memorises the training pieces
(performer, guitar, camera, lighting) and learns nothing that transfers to unseen performers. A crude sync check
(strip pixel change vs label onsets, 40 records) showed no peak at any lag: inconclusive, the fretting hand moves
all the time; the per-piece audio sync (corr ~0.99) is the real check.

Run `outputs/runs/2026-11-30_cp17_v2n_A/` (best.safetensors = step 18k). Not yet evaluated on the test sets (17e).

**Next (proposed):** look at the val predictions (constant pitches? onsets at the right times with wrong pitch?)
to decide between run D (full strip, picking hand), more regularisation (lower lr, frozen feature extractor), or
B / C.

### 17d — run D: piano init, full-string strips (Nov 30)

Same settings as A, strips nut → bridge (`v2n_guitar/full`, picking hand visible). 2.0 h.

| step | D val note F1 | D P | D R | D val frame F1 | D val loss | A val note F1 | A val loss |
|---|---|---|---|---|---|---|---|
| 500–6,000 | 0.0 | 0.0 | 0.0 | ≤ 0.1 % | 0.110–0.112 | 0.0 | 0.110–0.111 |
| 8,000 | 0.2 % | 3.0 % | 0.1 % | 0.2 % | 0.109 | 0.1 % | 0.110 |
| 10,000 | 0.4 % | 5.1 % | 0.2 % | 0.8 % | 0.109 | 0.1 % | 0.109 |
| 13,000 | 1.5 % | 12.5 % | 0.8 % | 3.1 % | 0.117 | 0.6 % | 0.112 |
| 16,000 | 1.9 % | 13.9 % | 1.0 % | 4.3 % | 0.123 | 0.8 % | 0.115 |
| **19,000 (best)** | **2.4 %** | 14.0 % | 1.4 % | 4.8 % | 0.123 | 1.2 % | 0.116 |
| 20,000 | 2.3 % | 14.6 % | 1.3 % | 4.7 % | 0.124 | 0.9 % | 0.116 |

- The picking hand helps a little: D is ahead of A at almost every eval from 8k on, about twice A's precision
  and recall at the best checkpoint.
- Same memorisation as A, slightly stronger: final train frame loss 0.039 (A 0.039), val frame loss 0.102
  (A 0.094; video-blind per-pitch prior 0.088), val onset loss 0.011; val loss rises from ~11k.
- 2.4 % is at the level of the zero-shot baselines on GAPS test (MMAudio 3.1 %, chance 2.1 %), although on a
  different set (val, 24 pieces) and not yet with the masked test evaluation (17e).

Conclusion so far: the view (fret vs full strip) is not the main bottleneck; generalisation to unseen performers /
guitars / cameras from ~6 h of data is. B (ConvNeXt ImageNet) and C (scratch) are likely to fail the same way.

**Next (proposed):** D's val predictions (onsets at the right times with wrong pitch, or a few constant pitches?
timing-only F1), then a regularised D (lr 1e-4, frozen piano feature extractor, early stop by val loss).

### 17d — what does run D get right? Val predictions (`35d`, Nov 30)

`scripts/35d_analyse_v2n_val.py --run outputs/runs/2026-11-30_cp17_v2n_D` (env v2n): best.safetensors (step 19k)
on all 115 val records (0.71 h, 9,942 label notes), pooled over records; control = another val record's
prediction scored against this record's labels. Outputs in `<run>/val_analysis/` (summary.txt,
threshold_sweep.csv, per_record.json, pitch_hist.png, rolls/).

At V2N's decoding threshold (onset 0.5) the model predicts only **504 notes** for 9,942 label notes, but what it
predicts is mostly real:

| | run D | control / prior |
|---|---|---|
| note precision (pitch, 50 ms) | 26.6 % | 2.1 % (other record) |
| timing precision (pitch ignored) | 41.6 % | 23.0 % (other record) |
| onset prob vs label onsets, correlation | 0.20 at lag 0 (0.197 at −1) | ≈ −0.01 (other record) |
| timing-matched onsets with the exact pitch | 61.4 % (octave 3.3 %, ±1–2 st 6.5 %, other 28.8 %) | — |
| frame: rank of the sounding label pitch (of 88) | median 5 | median 10 (training pitch frequency) |
| frame: top-1 pitch actually sounding | 40.2 % | 18.5 % |

So the model does read timing **and** pitch from the video; it is under-confident (trained on onset labels that are
mostly 0, its onset probabilities rarely reach 0.5). Decoding the same probabilities with lower onset thresholds
(frame threshold 0.5; changing it made no difference):

| onset threshold | predicted notes | note P | note R | **note F1@50** | timing F1 |
|---|---|---|---|---|---|
| 0.5 (V2N default) | 504 | 26.6 % | 1.3 % | 2.6 % | 5.1 % |
| 0.3 | 2,404 | 16.8 % | 4.1 % | 6.6 % | 17.7 % |
| 0.2 | 5,024 | 14.0 % | 7.1 % | 9.4 % | 27.7 % |
| 0.15 | 7,468 | 12.3 % | 9.2 % | 10.5 % | 32.4 % |
| **0.1** | 11,674 | 10.3 % | 12.1 % | **11.1 %** | 36.0 % |
| 0.07 | 15,862 | 8.4 % | 13.4 % | 10.3 % | 36.1 % |
| 0.05 | 20,173 | 7.2 % | 14.6 % | 9.6 % | 36.9 % |

(The 2.6 % at 0.5 differs from the trainer's 2.4 % at step 19k: own pooling and label handling, notes that started
before a record dropped.) The roll images show onset-probability peaks on many label onsets and frame probability
in the right pitch bands, often also on a neighbouring pitch.

Caveats: the threshold (0.1) is chosen **on val** and must be fixed before the test evaluation (17e), so 11.1 % is
a val number; the best checkpoint was selected at threshold 0.5 (another step may be better at 0.1); run A has
probably been underestimated the same way. `V2NTranscriber` got an `onset_threshold=` argument for this.

**Next (proposed):** the same analysis on run A; then 17e: A and D on the GAPS test clips (masked, as in the
baseline table) and GuiFiR / magcil at onset threshold 0.1. A regularised D / runs B, C only after that.

#### Val analysis of run A (`35d`, Nov 30)

Run `2026-11-30_cp17_v2n_A/val_analysis/`. Same picture as D: reads the video, under-confident; 0.1 is also A's
best onset threshold.

| | A (fretting-hand strips) | D (full-string strips) |
|---|---|---|
| note F1@50, onset threshold 0.5 | 1.4 % | 2.6 % |
| **note F1@50, onset threshold 0.1** | **9.6 %** | **11.1 %** |
| timing F1 at 0.1 | 32.2 % | 36.0 % |
| onset-prob vs label onsets, peak correlation (control ≈ 0) | 0.144 at lag −1 (0.130 at 0) | 0.201 at lag 0 |
| timing-matched onsets with the exact pitch (at 0.5) | 70.3 % | 61.4 % |
| frame: top-1 pitch actually sounding (prior 18.5 %) | 42.6 % | 40.2 % |

Pitch comes from the fretting hand (A as good or slightly better); onset timing is better with the picking hand in
the strip (D), and A's onsets come about one frame early. Onset threshold **0.1 fixed for 17e** (both runs).

#### 17e: run D on the three test sets (Nov 30)

`30g_run_v2n.py` got `--onset-threshold`; pipeline `outputs/logs/cp17_17e_D.sh` (log `cp17_17e_D.log`): D on the
`strips_full/` test strips, systems `v2n_ft_D` (threshold 0.1) and `v2n_ft_D_t05` (0.5, comparison), `30e` masked
with the `strips/` valid masks + other-video control, `31a` tab recall. Runs `2026-11-30_cp17_v2n_D_{gaps,guifir,magcil}`.

| set (labels) | clips | **V2N-D @0.1** | V2N-D @0.5 | V2N-D other video | MMAudio | ThinkSound | MMAudio LoRA A | chance (real audio, other video) |
|---|---|---|---|---|---|---|---|---|
| GAPS (real MIDI) | 74 | **9.1** | 1.6 | 1.5 | 3.1 | 3.0 | 3.2 | 2.1 |
| GuiFiR-Vid (pseudo-GT) | 32 | **5.7** | 2.4 | 1.2 | 2.7 | 3.0 | 3.2 | 1.6 |
| magcil (pseudo-GT) | 23 | **12.7** | 1.8 | 2.0 | 5.9 | 5.9 | 6.1 | 4.3 |

Note F1@50 in %, no prompt for the V2A models. Other numbers for D @0.1 (GAPS / GuiFiR / magcil): onset F1@100
16.3 / 10.3 / 20.8, frame F1 21.6 / 14.8 / 20.2 (MMAudio 10.3 / 10.8 / 7.0), timing F1 33.2 / 33.0 / 41.1
(MMAudio 35.5 / 27.5 / 46.8), notes per clip 36 / 32 / 38 (reference 32 / 32 / 51).

- **First system clearly above chance and above all zero-shot baselines on every set**, and it uses the video:
  note F1 own vs other video GAPS 9.1 vs 1.5 (better on 72 % of clips, p 3e-9), GuiFiR 5.7 vs 1.2 (p 1e-4),
  magcil 12.7 vs 2.0 (p 1e-4). Chroma and onset correlation also above the control (p ≤ 0.02); timing F1 above the
  control on GAPS (p 5e-6) and GuiFiR (p 0.016), not on magcil (p 0.22).
- **GAPS seen / unseen performers** (performers of the V2N train records): seen 26 clips / 7 performers 11.2 %,
  unseen 48 / 19 performers **7.9 %** (other video 1.6 / 1.5; unseen own vs other p 1e-5) → generalises to new
  performers, some benefit from seen ones.
- **Cross-dataset** (trained on GAPS classical only): works on steel-string GuiFiR and electric magcil, best on
  magcil (close, static, well-lit view).
- GuiFiR tab recall (onset ±100 ms, `high_first+capo`): **11.8 %** (0.5: 1.7 %) vs MMAudio 6.1 %, LoRA A 6.6 %,
  reference 69.9 %, chance 3.0 %.
- Threshold 0.5 gives near silence again on test (median 1 / 0 / 0 notes per clip): the threshold choice is essential.
- Still far from the real-audio ceiling (93.6 % on GAPS). Rolls (3 per set, threshold 0.1): `<clips-dir>/plots/v2n/*__v2n_ft_D.png`.

**Next (proposed):** 17e for run A (fretting-hand strips) at 0.1; regularise D against memorisation (stronger
augmentation, freeze early layers, select the checkpoint at threshold 0.1); then B, C.

#### 17e: run A on the three test sets (Dec 1)

Same pipeline on the fretting-hand `strips/` (`outputs/logs/cp17_17e_A.sh`, log `cp17_17e_A.log`), systems
`v2n_ft_A` (0.1) and `v2n_ft_A_t05`. Runs `2026-12-01_cp17_v2n_A_{gaps,guifir,magcil}` (also score D for paired tests).

| set | **A @0.1** | A other video | A @0.5 | **D @0.1** | D vs A note F1 (p) | D vs A timing F1 (p) |
|---|---|---|---|---|---|---|
| GAPS | **7.0** | 1.6 | 1.4 | **9.1** | 0.010 | 4e-5 |
| GuiFiR-Vid | **5.9** | 0.4 | 0.4 | **5.7** | 0.97 | 8e-4 |
| magcil | **9.1** | 2.5 | 0.3 | **12.7** | 0.042 | 0.31 |

Note F1@50 in %. Other A numbers (GAPS / GuiFiR / magcil): frame F1 21.5 / 14.5 / 15.4 (D 21.6 / 14.8 / 20.2), timing
F1 26.8 / 21.0 / 38.2 (D 33.2 / 33.0 / 41.1), onset correlation 0.03 / 0.03 / 0.02 (D 0.14 / 0.18 / 0.02).

- A also clearly above all zero-shot baselines and uses the video (own vs other video p ≤ 0.005 on every set).
- GAPS seen / unseen performers: A 8.1 / **6.4 %** (D 11.2 / 7.9 %; A own vs other video unseen p 7e-5).
- **Full-string strips (D) help, mostly through timing:** D's timing F1 is higher on GAPS and GuiFiR (D better on
  72–75 % of clips) and its onset probabilities follow the real onsets (correlation 0.14–0.18 vs 0.03); note F1 D > A
  on GAPS and magcil, equal on GuiFiR. Frame F1 (pitch) is the same → pitch comes from the fretting hand, onsets
  from the picking hand, as expected.
- GuiFiR tab recall A 7.9 % (D 11.8 %, MMAudio 6.1 %, chance 3.0 %).

### 17d — regularised D: plan, code, checks (Dec 3)

Plan approved Dec 3: `docs/notes/2026-12-03_cp17_regularised_D_plan.md`. Why: A and D memorise the training pieces
(val loss rises from ~11k of 20k steps) and their best checkpoints were picked at onset threshold 0.5, although we
decode at 0.1. Four runs = D (piano init, full-string strips, 20k steps) plus one change each, all with the best
checkpoint picked on val at threshold 0.1:

| run | change | status |
|---|---|---|
| D-sel | none (control: checkpoint choice at 0.1 only) | started Dec 3 |
| D-aug | stronger augmentation: zoom-in 1.0–1.05 + random crop, brightness ±0.25 p 0.8, rotation 1° p 0.5 (erase, noise as V2N; never flipped) | queued |
| D-freeze | stem + layer1–2 of the piano ResNet frozen (0.68 M of 24.94 M weights, BatchNorm statistics kept), lr 1e-4 | queued |
| D-reg | aug + freeze, only if both help by ≥ 1 point val note F1 | decided automatically after the three |

Code: `35c_train_v2n.py --suffix --select-threshold --aug strong --freeze early --lr` (V2N repo unmodified; the
threshold is V2N's `eval.decoding.onset_threshold`, used only by the val eval). Albumentations 2.0.8 cannot pad a
stack of grayscale frames in its random crop → zoom-in instead of the planned shrink (0.95–1.0). Checks: frozen
parts bit-identical after training steps (incl. BatchNorm statistics), later layers change; augmentation sheet (same
change on all 25 frames of a clip, no flip); 40-step smoke run with all options + torch.compile (4.6 steps/s vs 2.9
for D). Pipeline `outputs/logs/cp17_regD.sh`, log `outputs/logs/2026-12-03_cp17_regD.log`, runs
`outputs/runs/2026-12-03_cp17_v2n_D_{sel,aug,freeze[,reg]}/`. Only the best run (val) goes to the test sets.

### 17d — regularised D: results on val (Dec 3)

Chain finished 19:21 (D-sel ~2.4 h, D-aug ~2 h, D-freeze ~1.5 h). D-reg skipped automatically: freezing did not
help, so D-reg would have repeated D-aug.

| run | best val note F1, training-time eval (mean over records, thr 0.1) | step | pooled `35d` at thr 0.1: note F1 (P / R) | timing F1 | top-1 frame pitch sounding | val loss at 20k |
|---|---|---|---|---|---|---|
| D (Nov 30, ckpt picked at 0.5) | — | 19k | 11.1 % (10.3 / 12.1) | 36.0 % | 40.2 % | rising from ~11k |
| D-sel | 7.66 % | 17.5k | 10.4 % (9.9 / 11.0) | 34.7 % | 40.5 % | 0.118, rising from ~8.5k |
| **D-aug** | **8.84 %** | 16k | **12.9 % (12.1 / 13.9)** | **38.1 %** | **43.2 %** | **0.109, ~flat from ~8.5k** |
| D-freeze | 1.82 % | 12.5k | 2.1 % (5.8 / 1.3) | 14.3 % | 22.0 % | 0.120 |

(other-record control, pooled at 0.5: note F1 ≤ 0.1 % for all runs.)

- **D-aug is the best run** on both measures: +1.2 points over D-sel in the training-time eval (≥ 1 point rule:
  helps), +2.5 pooled over D-sel and +1.8 over D. Its val loss stops rising (less memorisation); onset-probability
  correlation with label onsets at lag 0 / −1: 0.22 / 0.24 (D 0.20 / 0.20). Threshold sweep: 0.1 still best for
  note F1 (0.15: 12.5 %, 0.07: 12.2 %) → keep 0.1 for 17e.
- **Checkpoint choice alone (D-sel) did not help**: pooled 10.4 % vs D's 11.1 % (different run, same settings:
  run-to-run noise of ~0.7 points is plausible, so differences below ~1 point stay uninterpretable, as assumed in the plan).
- **D-freeze barely learns** (frame F1 ≤ 4 %); only 0.68 M weights are frozen, so the cause is mainly lr 1e-4,
  too slow for 20k steps. Freezing early piano layers is not pursued further.
- Next: 17e with D-aug only (test sets, threshold 0.1, strips_full), then B and C on the full strips, compared with D-sel.

### 17e — run D-aug on the test sets (Dec 3)

Pipeline `outputs/logs/cp17_17e_Daug.sh` (= 17e of D: strips_full, onset threshold 0.1, masked, other-video
control; log `outputs/logs/2026-12-03_cp17_17e_Daug.log`), runs `outputs/runs/2026-12-03_cp17_v2n_Daug_{gaps,guifir,magcil}`.
Paired Wilcoxon over clips, D-aug vs D:

| set | note F1@50 D-aug / D | p | timing F1 D-aug / D | frame F1 D-aug / D | other video (D-aug) | notes / clip D-aug / D |
|---|---|---|---|---|---|---|
| GAPS (74) | 8.7 / 9.1 | 0.97 | 31.1 / 33.2 (p 0.12) | 19.8 / 21.6 (p 0.09) | 1.8 | 36.9 / 36.2 |
| GAPS seen performers (36) | 10.6 / 10.7 | 0.95 | 30.5 / 33.8 | 24.8 / 25.4 | | |
| GAPS unseen performers (38) | 6.9 / 7.6 | 0.99 | 31.6 / 32.6 | 15.0 / 18.0 (p 0.04) | | |
| GuiFiR-Vid (32, pseudo-GT) | **9.8** / 5.7 | 0.002 | 34.4 / 33.0 | 18.9 / 14.8 (p 0.02) | 1.3 | 37.5 / 32.0 |
| magcil (23, pseudo-GT) | 6.8 / **12.7** | 0.006 | 31.5 / 41.1 | 12.3 / 20.1 (p 0.004) | 2.0 | 25.0 / 38.1 |

- D-aug beats its other-video control on all three sets (p ≤ 0.009). At threshold 0.5 it is near silence again
  (GAPS 2.4 %, 25 of 74 clips without notes).
- GuiFiR tab recall 17.8 % (D 11.8 %, MMAudio 6.1 %, chance 3.0 %).
- **The val gain does not carry over to the GAPS test set**: equal to D on all, seen and unseen performers (frame F1
  on unseen performers even 3 points lower). Cross-dataset it splits: much better on GuiFiR-Vid (steel-string,
  front view), much worse on magcil (electric, smartphone close-up: fewer notes, onset probabilities lower, max per
  clip median 0.34 vs GAPS 0.56). So the +1.8 val points over D (+2.5 over D-sel) are within the run-to-run and
  val-vs-test spread; we have no evidence that strong augmentation helps on real-MIDI test data.
- By the plan's rule (choice on val, test not used to choose) D-aug stays the reported regularised run; D stays in
  the table as well.

### 17d — runs B and C on the full-string strips (Dec 3/4)

Pipeline `outputs/logs/cp17_BC.sh` (log `outputs/logs/2026-12-03_cp17_BC.log`): `35c --run B|C --version full
--suffix _full --select-threshold 0.1`, all other settings as D-sel (20k steps, lr 5e-4, batch 8 × 2). Runs
`outputs/runs/2026-12-03_cp17_v2n_B_full` (ConvNeXt-T ImageNet-22k init, 40.95 M weights, 22:08–00:43) and
`outputs/runs/2026-12-04_cp17_v2n_C_full` (S2S ResNet-18, V2N's default random init, 24.94 M, 00:43–03:08; dated
12-04 because it started after midnight, so the summary line of the pipeline did not find it).

- **Neither learns anything**: val note F1 0.0 % and frame F1 0.0 % at every one of the 40 evaluations (D-sel 7.66 %).
  Train frame loss falls to ~0.091 by step ~3k and stays there (= the video-blind per-pitch prior 0.088; D-sel ends
  at 0.038). The B and C loss curves agree to 3–4 digits = constant output, independent of the input. Gradient
  norms normal (0.04–0.08, no explosion / vanishing).
- **Overfit check, one training record (`001_mvswc_s0_r0`, 22 s), threshold 0.1**: 300 steps: D note F1 79 %, C and B
  0 % (frame F1 29.8 % for both = constant output). C with **3,000 steps**: stays at the prior until ~900 steps,
  then learns: note F1 2.0 (900) → 15.3 (1,500) → 45.7 (2,100) → 69.6 % (3,000), frame F1 86.6 %. Runs
  `outputs/runs/2026-12-04_cp17_v2n_{D,C,B}_ovf_sanity`, `…_C_ovf3k_sanity`.
- Reading: the pipeline works from scratch too, but a randomly initialised V2N first settles on the pitch prior and
  needs many steps to leave it; even one record took ~1k steps (D: < 300). On 1,048 records it never left it within
  20k steps. **The piano weights are what lets V2N learn guitar from 6 h of data in this budget.**
- **17e B and C** (`outputs/logs/cp17_17e_BC.sh`, runs `outputs/runs/2026-12-04_cp17_v2n_BC_{gaps,guifir,magcil}`):
  no notes on any test clip (max onset probability constant over all clips: B 0.045, C 0.047) → all metrics 0.0,
  GuiFiR tab recall 0.0 %. Rows with 0 in the results table (Luckey, Dec 4).
- Extra run (Luckey, Dec 4): C with **60k steps** (3× the budget, cosine schedule over 60k), to see whether random
  init leaves the prior with more steps: `35c --run C --version full --suffix _full_60k --select-threshold 0.1
  --max-steps 60000`.
- **C, 60k steps — result (Dec 4, 08:56–16:43, 7.8 h; run `outputs/runs/2026-12-04_cp17_v2n_C_full_60k`, log
  `outputs/logs/2026-12-04_cp17_C_60k.log`):** still **no learning**: val note F1 and frame F1 0.0 at all 120
  evaluations, val loss flat at 0.113, train frame loss 0.092 at 7.5k and 0.0915 at 60k (prior 0.088; D-sel 0.038
  after 20k). 1.76 epochs. Three times the steps do not get a randomly initialised V2N past the pitch prior on
  the full GAPS training set (on one record it took ~1k steps). Conclusion unchanged: with ~6 h of guitar video,
  V2N learns only from the piano weights. No test evaluation (would be 0 as for C at 20k).

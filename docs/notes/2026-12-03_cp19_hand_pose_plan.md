# CP19 — hand-pose feasibility check (plan)

Status: **approved 2026-12-03** (Luckey): dedicated hand model only, go rule 70 % / 50 % as below, picking-hand
check included, CP19 = start of the own-model phase. Starts when the GPU is free (after the CP17 regularised D chain). First step of the own-model phase; it trains
nothing. Can run alongside CP17/CP18 whenever the GPU is free (the regularised D chain uses it until ~18:45 on Dec 3).

## Question

Can an off-the-shelf hand-pose model find the fingertips on our guitar videos well enough to serve as
**pseudo-labels for a hand / finger head** in the own model (or as an extra input stream)? Answer with
numbers before any model work, so a "no" costs one day, not two weeks.

> **Learn — pseudo-labels and auxiliary heads.** A head learns by comparing its output with a correct answer.
> Nobody has drawn finger positions on GAPS, so we would let an existing hand-pose model produce them and treat
> its output as the answer (pseudo-labels, like the GAPS transcription model's notes are pseudo-GT on GuiFiR-Vid).
> A hand head next to the onset / frame heads is an *auxiliary* head: we do not need its output at the end, but
> training it forces the image part of the network to look at the fingers, which is where pitch comes from. It only
> helps if the pseudo-labels are mostly right; wrong labels teach the network the wrong thing. That is what this
> check measures.

## What we already have

- `baselines/foley_music_pose.py` (CP15): MMPose whole-body model (RTMDet-m person detector + RTMPose-m,
  COCO-WholeBody 133 points, incl. **21 points per hand**: wrist, 4 joints per finger, fingertips last), env
  `guitar2midi`. Used so far only for Foley Music's body + hand input.
- Per-frame fretboard corners of all 129 test clips (`strips/<clip>_corners.npy`) → the homography from video to
  strip coordinates, the same one that made the strips.
- The strip check videos (`<clips-dir>/strips_videos/`, 30m) to draw on.
- An independent check of finger positions on GuiFiR-Vid: the manual tablature says, at ~20 frames per clip,
  which fret is pressed on which string.

## Steps

- **19a — keypoints.** MMPose's **dedicated hand model** (RTMPose-m trained on hands, 21 points per hand: wrist,
  4 joints per finger, fingertips last) on every frame of the 129 test clips (GAPS 74, GuiFiR-Vid 32, magcil 23;
  ~26k frames). Decided Dec 3 (Luckey): no whole-body model. The pose model runs on the original video frame (not on
  the strip), on a **crop around the guitar** (box of the tracked headstock → bridge quad + margin, at full video
  resolution), so the hands get more pixels than in a whole-frame run and no person detection is needed; hands
  inside the crop are found with MMPose's hand detector (RTMDet hand). Fretting vs picking hand = the hand nearer
  the nut vs the bridge along the neck. Save per frame 2 hands × 21 × (x, y, score) in video pixels:
  `<clips-dir>/hand_pose/<clip>.npy`. Model weights and version recorded in the log.
- **19b — into the strip.** *(unchanged)* Map the keypoints with each frame's homography into fret-strip and full-strip
  coordinates; express fretting-hand fingertips as (fret position, string position) along the neck.
- **19c — look and measure.**
  - Check videos: fingertips and hand skeleton drawn on the existing strip videos (new versions
    `strips_videos_hands/`), plus a contact sheet of ~30 frames across the three sets.
  - Detection rate: share of valid frames where the fretting hand's fingertips are found (score ≥ 0.5) and lie on
    the neck.
  - Jitter: frame-to-frame movement of a fingertip while the hand is still (median, in fret widths).
  - **GuiFiR-Vid tab agreement (main number):** at the tab frames, for every pressed (string, fret), is there a
    fretting fingertip within ½ fret and ½ string spacing of that position? Compare with chance (fingertips
    of another frame of the same clip). Open strings (fret 0) are skipped: no finger.
  - **Picking hand (included, Dec 3)** (full strips only): do the picking-hand fingertips move more around the label
    onsets than elsewhere (fingertip speed in ±2 frames of an onset vs a time-shifted control, paired test over
    clips; GAPS real MIDI, GuiFiR-Vid / magcil pseudo-GT)? This says whether the picking hand could help timing.
- **19d — decision** (written into the log with the numbers).

## Decision rule (proposed)

- **Go** (hand head becomes part of the own-model plan): fretting fingertips found in ≥ 70 % of valid frames
  **and** GuiFiR tab agreement clearly above the shuffled control (paired test, p < 0.05) and above ~50 %.
- **Try a larger crop / higher input resolution** if detection is the problem (hands too small) but the found
  points sit right.
- **No-go**: the time goes to the other own-model ideas (equal-fret-width warp, taller strips, picking-hand crop);
  the numbers still go into the thesis as the reason why.

## Not in this checkpoint

No training, no new head, no change to CP17 runs. If it is a go, the hand head is designed after CP18, together
with the other own-model choices, and the keypoints are then also computed for the GAPS train/val strips
(only train/val clips may become training labels; the 129 test clips stay evaluation-only).

## Time

~1 day: 19a ~½ h GPU + code (hand detector + pose model install / download first), 19b/19c ½ day, writing up ½ h. Target: done by ~Dec 6, before the own-model
brainstorm after CP18 (~Dec 14). Experiment freeze Jan 6.

## Open points for approval

1. ~~Whole-body model first?~~ Decided: dedicated hand model on a guitar crop only.
2. ~~Go thresholds?~~ Decided: GuiFiR tab agreement as the main number; go at ≥ 70 % detection and ≥ 50 % tab agreement, clearly above the shuffled control.
3. ~~Picking-hand timing check?~~ Decided: included.
4. ~~Numbering?~~ Decided: CP19 = start of the own-model phase (CP18 stays the end of the baseline study).

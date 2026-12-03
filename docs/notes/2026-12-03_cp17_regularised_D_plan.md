# CP17 — regularised run D (plan)

Status: **approved 2026-12-03** (Luckey: all four runs; open points 2 and 3 taken as proposed: freeze stem + layer1–2, ≥ 1 point rule). Deviations found while implementing are marked *(impl.)*. Part of CP17 step 17d/17e; the approved CP17 plan
(`2026-11-27_cp17_v2n_guitar_plan.md`) stays valid, runs B and C follow afterwards (since Dec 3 on the full-string strips, compared with D-sel).

## Why

Runs A and D (17d, Nov 30) learn something real but **memorise the training pieces**:

- training frame loss 0.088 → 0.039, validation frame loss stays at 0.094–0.102 (video-blind pitch prior 0.088);
  validation loss rises from ~11k of 20k steps;
- the best checkpoint was chosen at V2N's onset threshold **0.5**, but the model is under-confident and we decode at
  **0.1** (chosen on val). Which step is best *at 0.1* is unknown: only steps 19k and 20k were kept.

Test result of D at 0.1: note F1@50 GAPS 9.1 % (unseen performers 7.9 %), GuiFiR-Vid 5.7 %, magcil 12.7 %.
Validation: 11.1 %. **Question:** does stopping and regularising against memorisation raise the val note F1 at 0.1?

> **Learn — memorisation (overfitting).** With 6.3 h of training video from ~150 players, the model can lower its
> training loss in two ways: learn "this finger shape on this fret = this pitch" (transfers to new players), or
> learn "this guitar, this room, this player at this moment = this note" (works only on the training pieces). The
> second is easier, so it wins unless we make it harder. Signs: training loss keeps falling, validation loss
> (unseen players) rises. Regularisation = anything that makes memorising harder than learning the general rule:
> fewer trainable weights, smaller steps, noisier inputs.

## Runs (all = run D: piano init, full-string strips, same data, 20k steps, batch 8 × 2)

| run | change vs D | question | GPU |
|---|---|---|---|
| **D-sel** | none, but the checkpoint is chosen at onset threshold **0.1** | how much does the right checkpoint choice alone give? (control for the others) | ~2 h |
| **D-aug** | stronger augmentation (below) | do noisier inputs reduce memorisation? | ~2 h |
| **D-freeze** | ResNet stem + layer1–2 of the piano feature extractor frozen; lr 1e-4 instead of 5e-4 | does keeping the piano's low-level visual features (edges, strings, fingers) and taking smaller steps help? | ~1.5 h |
| **D-reg** | D-aug + D-freeze, only the parts that helped | best combination | ~2 h |

Order D-sel → D-aug → D-freeze → D-reg. Each run is evaluated on val at threshold 0.1 every 500 steps (V2N's own
eval callback, `eval.decoding.onset_threshold: 0.1`), and the best step is kept. About 8 h of GPU in total; runs go
one after another (overnight).

All four runs change one thing against D-sel, except D-reg, so each effect can be read separately.

### Augmentation (D-aug), from V2N's own `AlbumentationsVideoTransform` options (no V2N code change)

| option | V2N / D | D-aug | why |
|---|---|---|---|
| spatial jitter (random crop + rescale) | off | **on**, zoom-in 1.0–1.05 + random crop back to 800×144 *(impl.: planned 0.95–1.0; a shrink needs padding, and albumentations 2.0.8's crop cannot pad a stack of grayscale frames)* | imitates small tracking errors (our tracker: median 1.9 % of the neck) and other zooms |
| brightness | ±0.1, p 0.4 | ±0.25, p 0.8 | GAPS lighting differs a lot between videos |
| rotation | 0.2°, p 0.4 | 1.0°, p 0.5 | imitates a slightly tilted warp |
| random erase | p 0.5 | p 0.5 (same) | — |
| Gaussian noise | on | on (same) | — |
| horizontal flip | off | **off** | a flip would swap nut and bridge, so pitch would change |

The same random change is applied to all 25 frames of a 1 s clip (checked in 17d).

### Freezing (D-freeze)

Frozen = the stem (conv1, bn1) and layer1–2 of the S2S ResNet-18, with their BatchNorm layers kept in eval mode
(otherwise their running statistics would still drift). Still trained: layer3–4, the 5-frame aggregation, the
position (slope) module, projection, Conformer and heads. The exact layer names are checked in the code when this
is implemented. lr 1e-4 (V2N 5e-4), with warm-up and cosine schedule as before.

*(impl.)* Layer names: `feature_extractor.block0` (conv1, bn1, relu, maxpool), `layer1`, `layer2`; the 5-frame aggregation (Conv3d) sits between block0 and layer1 and stays trainable. These early parts are small: **0.68 M of 24.94 M** parameters frozen, so in D-freeze the lower learning rate is the larger change. Check (5 steps, lr 1e-3): block0 / layer1 / layer2 weights and BatchNorm statistics bit-identical, aggregation / layer3 / layer4 changed.

> **Learn — freezing and learning rate.** The early layers of an image network detect simple things (edges,
> lines, blobs) that are the same on a piano and a fretboard; the late layers combine them into task-specific
> patterns. Freezing the early layers keeps the general part from the piano and lets only the specific part adapt,
> so there are fewer weights that could memorise. A smaller learning rate means smaller steps away from the piano
> weights; it slows memorisation down, but can also slow down learning.

## Code changes (small, in `scripts/35c_train_v2n.py`; V2N repo stays unmodified)

- `--select-threshold 0.1` → `eval.decoding.onset_threshold` (V2N config key; it is only used for the val eval).
- `--aug strong` → the augmentation settings above.
- `--freeze early` → `requires_grad=False` + BatchNorm eval mode for the stem and layer1–2.
- `--lr`, `--suffix` (run names `…_cp17_v2n_D_sel`, `_D_aug`, `_D_freeze`, `_D_reg`).
- Checks before the long runs: frozen layers unchanged after 50 steps (weights and BN statistics identical);
  augmented clips look right (sheet of 3 clips × 5 frames); config dump shows threshold 0.1.

*(impl.)* Checks done (Dec 3): config dump shows onset threshold 0.1 / lr 1e-4 / strong augmentation; augmentation sheet of 3 training records (2 draws each, first and last frame: same change on all 25 frames, no flip); 40-step smoke run through V2N's trainer with all options + torch.compile (4.6 steps/s; D: 2.9). Pipeline `outputs/logs/cp17_regD.sh` (log `2026-12-03_cp17_regD.log`) runs D-sel → D-aug → D-freeze and starts D-reg only if both changes pass the ≥ 1 point rule (if only one passes, D-reg would repeat that run).

## Evaluation and decision rule

- Compare on **val only**, at threshold 0.1: note F1@50, timing F1, frame F1, val loss curves (memorisation:
  gap between train and val frame loss), and the step at which each run is best.
- A change counts as helping if val note F1 rises by **≥ 1 point** over D-sel (val has 9,942 notes; smaller
  differences are within run-to-run noise, which we do not measure).
- **Only the single best run** goes to the test sets (17e pipeline: 74 GAPS / 32 GuiFiR-Vid / 23 magcil clips,
  masked, other-video control, GuiFiR tab recall, seen / unseen performers) and gets a row in the results table.
  The other runs are reported with their val numbers only, so the test sets are not used to choose.
- If no run beats D-sel by ≥ 1 point: keep D (and D-sel's checkpoint if better), note "regularisation did not help
  with ~6 h of data", and go on to B and C.

## Time

Code + checks ~half a day, 4 runs ~8 h GPU (overnight), val comparison + test evaluation of the best run ~half a
day. Target: done by ~Dec 6, then B and C (~Dec 7–10), CP17 by ~Dec 12 as planned.

## Open points for approval

1. Four runs as above, or only D-sel + D-reg (all changes at once, ~4 h, but the effects cannot be separated)?
2. Freeze the stem + layer1–2 only, or the whole piano feature extractor (more radical, faster)?
3. Is the ≥ 1 point rule for "helps" fine?

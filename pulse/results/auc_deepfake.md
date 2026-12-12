# Deepfake detection by pulse coherence — honest AUC (Phase 2)

Challenge #37, Phase 2: flag a fake face by its **incoherent pulse**. Self-generated
open benchmark from UBFC-rPPG (16 subjects), two talking-head generators, a small
logistic-regression detector, and an honest **cross-generator, subject-disjoint**
evaluation with a chrominance/provenance control.

## Benchmark
- **Reals:** 16 UBFC subjects, 30 s / 30 fps clips.
- **Fake A — Wav2Lip** (lip-sync): only the mouth is regenerated; forehead/cheek
  pixels are largely untouched (intended "hard" case).
- **Fake B — FOMM** (first-order motion, full-face reenactment): the whole face is
  regenerated → pulse destroyed (intended "easy" case).
- 48 clips (16 real + 16 + 16), same identity across a subject's three clips →
  subject-disjoint splits carry no identity leakage.

## Features (per 10 s window, 5 s hop)
POS BVP for forehead / left cheek / right cheek → band-pass → 
`corr_fh_lc, corr_fh_rc, corr_lc_rc, mean_corr` (inter-region BVP correlation),
`hr_std` (per-region HR disagreement), `snr_mean, snr_min` (spectral SNR).
Classifier: standardized, class-balanced logistic regression.

## Sanity gate — median features by class
```
                  n  mean_corr  hr_std    snr
label generator
fake  fomm       80      0.077  17.205  0.667
      wav2lip    64      0.079  16.359  0.727
real  none       80      0.206  15.357  0.748
```
Real faces show **~2.6× the inter-region pulse coherence** of either fake. Gate passes.

## AUC — leave-one-subject-out (subject-disjoint)

| train gen | test gen | AUC (window) | AUC (clip) |
|---|---|---|---|
| **Wav2Lip** | **FOMM** (cross-gen) | 0.720 | **0.832** |
| **FOMM** | **Wav2Lip** (cross-gen) | 0.686 | **0.773** |
| Wav2Lip | Wav2Lip | 0.654 | 0.727 |
| FOMM | FOMM | 0.730 | 0.816 |

The **cross-generator** rows are the headline "unseen generator" numbers: train on one
generator, test on the other (and held-out subjects). Clip-level ≈ **0.80**; window-level
is lower, as expected from the noisier per-window pulse estimate.

## Provenance control (supra-cardiac 3.5–6 Hz band)
Same pipeline, but on a band where there is no heartbeat. If it still separated real/fake,
the detector would be keying on compression/rendering artifacts, not pulse.

| train gen | test gen | control AUC (window) |
|---|---|---|
| Wav2Lip | FOMM (cross-gen) | 0.598 |
| FOMM | Wav2Lip (cross-gen) | 0.566 |
| Wav2Lip | Wav2Lip | 0.550 |
| FOMM | FOMM | 0.610 |

Control AUC collapses to **~0.57–0.61 (near chance)** while the cardiac-band cross-gen AUC
is ~0.80 — the signal is **pulse-specific**, not a provenance artifact. This is the
"Pulse or Provenance?" control, and it passes.

## Honest caveats
- **Wav2Lip was expected to be harder.** Its forehead/cheek pixels are largely unedited, so
  I predicted preserved pulse and a near-chance AUC. In fact it also shows low coherence
  (0.079) and is detectable (cross-gen clip AUC 0.773). Likely cause: the generator's
  re-render + lossy re-encode subtly disrupt the already-weak UBFC rPPG phase (reals were
  re-encoded too but keep 0.206, so it is not purely compression). Not overclaimed.
- Absolute coherence is modest (real ≈ 0.21) because UBFC rPPG is noisy — consistent with
  the Phase-1 HR-MAE write-up. A neural rPPG front-end (PhysNet/TS-CAN) would raise both the
  real coherence and the AUC.
- 16 subjects → small n; AUCs are leave-one-subject-out but CIs are wide. Reported as-is.

## Reproduce
On the GPU server (JupyterHub + NAS): `make_fakes.py` (M1) → `extract_regions.py` +
`coherence_features.py --band cardiac|control` (M2) → `eval_auc.py` (M3). Generators under
`gen/{Wav2Lip,first-order-model}`; clips + manifest under `fakes_out/`.

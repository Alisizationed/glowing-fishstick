# HR-MAE on UBFC-rPPG (Kaggle mirror `ashfakyeafi/ubfc-2`, DATASET_2, 16 subjects)

Training-free remote-PPG. Pipeline: per-frame Haar face track → **skin-masked
forehead + both cheeks** ROIs → spatial-mean RGB → **POS** (Wang 2017) /
**CHROM** (de Haan 2013) → detrend → band-pass 0.7–3 Hz → FFT peak.
Reference HR = mean of ground-truth instantaneous HR (CMS50E oximeter,
`ground_truth.txt` line 2). Run on the Sigmoid GPU server (RTX 5080); 16 videos
(~28 GB) cached on the NAS, RGB traces cached for offline re-tuning.

## Final aggregate (16 subjects, skin-ROI)

| Method | MAE (bpm) | RMSE (bpm) | median \|err\| (bpm) |
|---|---|---|---|
| **CHROM** | **9.75** | 20.3 | **2.52** |
| POS | 9.99 | 20.4 | 3.01 |

**The median (~2.5 bpm) is the headline** — the method is accurate on most
clips. The mean is inflated by 3–4 low-SNR clips (see below). 12/16 subjects are
within ~4.7 bpm.

## Per-subject (CHROM)

| subj | ref | CHROM | err | | subj | ref | CHROM | err |
|---|---|---|---|---|---|---|---|---|
| 3 | 101.2 | 99.1 | −2.1 | | 13 | 107.1 | 109.5 | +2.4 |
| 4 | 112.3 | 111.0 | −1.2 | | 14 | 80.4 | 75.7 | −4.7 |
| 5 | 98.3 | 99.9 | +1.7 | | 15 | 115.8 | 115.7 | −0.1 |
| 8 | 111.2 | 111.2 | 0.0 | | 16 | 91.8 | 92.5 | +0.7 |
| 9 | 108.2 | 105.6 | −2.6 | | 17 | 85.4 | 82.0 | −3.4 |
| 10 | 109.8 | 119.5 | **+9.7** | | 18 | 103.8 | 124.2 | **+20.4** |
| 11 | 96.2 | 127.0 | **+30.8** | | 20 | 60.2 | 131.4 | **+71.2** |
| 12 | 66.0 | 65.1 | −0.9 | | 22 | 101.8 | 105.9 | +4.1 |

## What was tried and rejected (honesty)
The 4 outliers {10,11,18,20} all lock onto a ~2.1 Hz (≈125–131 bpm) peak
*regardless of true HR* — a shared non-cardiac artifact, not an ROI error
(a better skin ROI fixed subject22 but not these).
- **Harmonic disambiguation** (prefer a strong sub-harmonic): overfit — broke
  subject15 (115→53) while not even fixing subject20. Rejected.
- **120-bpm band cap**: its tighter filter edge shifted correct peaks
  (subject3 99→87, subject4 111→99). Rejected.

Closing the gap to the literature (~4 bpm POS/CHROM, rPPG-Toolbox) needs
neural rPPG (PhysNet/TS-CAN) — out of scope for this pass.

## The useful twist for Phase 2
These hard clips fail because their **pulse signal is incoherent / swamped** —
which is exactly the signal the deepfake detector keys on. Pulse incoherence is
our *fake* feature, so the HR-hard cases and the fake-detection thesis are the
same physics.

# Deepfake detection by pulse coherence - honest AUC

Features: corr_fh_lc, corr_fh_rc, corr_lc_rc, mean_corr, hr_std, snr_mean, snr_min. Classifier: logistic regression (standardized, balanced). Splits: leave-one-subject-out (subject-disjoint) and cross-generator.

## Sanity gate - median features by class

```
                  n  mean_corr  hr_std    snr
label generator                              
fake  fomm       80      0.077  17.205  0.667
      wav2lip    64      0.079  16.359  0.727
real  none       80      0.206  15.357  0.748
```

## AUC (window-level, leave-one-subject-out)

| train gen | test gen | AUC | n |
|---|---|---|---|
| wav2lip | fomm (cross-gen) | 0.720 | 160 |
| fomm | wav2lip (cross-gen) | 0.686 | 144 |
| wav2lip | wav2lip | 0.654 | 144 |
| fomm | fomm | 0.730 | 160 |

## AUC (clip-level)

| train gen | test gen | AUC | n |
|---|---|---|---|
| wav2lip | fomm (cross-gen) | 0.832 | 32 |
| fomm | wav2lip (cross-gen) | 0.773 | 32 |
| wav2lip | wav2lip | 0.727 | 32 |
| fomm | fomm | 0.816 | 32 |

## Provenance control (supra-cardiac 3.5-6 Hz band)

If these approach the real AUCs, separation is not pulse-specific.

| train gen | test gen | control AUC | n |
|---|---|---|---|
| wav2lip | fomm (cross-gen) | 0.598 | 160 |
| fomm | wav2lip (cross-gen) | 0.566 | 144 |
| wav2lip | wav2lip | 0.550 | 144 |
| fomm | fomm | 0.610 | 160 |

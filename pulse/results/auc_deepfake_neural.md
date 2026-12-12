# Neural rPPG front-end vs POS - honest AUC

Same windows for every row (features_neural.csv): POS region features, PhysNet whole-face reference features (PURE-pretrained, no UBFC training), and both combined. Logistic regression, leave-one-subject-out, cross-generator.

## Sanity gate - medians by class

```
                  n  mean_corr  mean_ref_corr  snr_ref
label generator                                       
fake  fomm       80      0.077         -0.077    0.671
      wav2lip    64      0.079         -0.101    0.583
real  none       80      0.206         -0.087    0.555
```


## Window-level AUC

| train → test | POS regions | Neural reference | Combined |
|---|---|---|---|
| wav2lip → fomm (cross-gen) | 0.720 | 0.466 | 0.693 |
| fomm → wav2lip (cross-gen) | 0.686 | 0.493 | 0.658 |
| wav2lip → wav2lip | 0.654 | 0.523 | 0.638 |
| fomm → fomm | 0.730 | 0.522 | 0.703 |

## Clip-level AUC

| train → test | POS regions | Neural reference | Combined |
|---|---|---|---|
| wav2lip → fomm (cross-gen) | 0.832 | 0.426 | 0.773 |
| fomm → wav2lip (cross-gen) | 0.773 | 0.453 | 0.711 |
| wav2lip → wav2lip | 0.727 | 0.512 | 0.723 |
| fomm → fomm | 0.816 | 0.539 | 0.773 |

## Provenance control (3.5-6 Hz), window-level

| train → test | POS regions | Neural reference | Combined |
|---|---|---|---|
| wav2lip → fomm (cross-gen) | 0.598 | 0.502 | 0.592 |
| fomm → wav2lip (cross-gen) | 0.566 | 0.521 | 0.557 |
| wav2lip → wav2lip | 0.550 | 0.470 | 0.517 |
| fomm → fomm | 0.610 | 0.496 | 0.608 |

# Pulseproof: spot a deepfake by its missing heartbeat

Every heartbeat slightly changes the colour of your skin. A webcam can pick this
up (remote photoplethysmography, **rPPG**). On a real face, the forehead and
both cheeks pulse together. A deepfake generator re-renders the face frame by
frame and doesn't model blood flow, so the regions stop agreeing. Pulseproof
measures that agreement live in the browser and flags faces whose pulse doesn't
add up.

Built for TUM/UTM FCIM hackathon **Challenge #37, "Five faces, five heartbeats,
one fake"**. The challenge is judged on heart-rate error (HR-MAE) and on AUC
against a deepfake generator the detector has never seen.

## Results

| What | Result |
|---|---|
| Cross-generator clip AUC (trained on one generator, tested on the other) | **0.83** Wav2Lip → FOMM, **0.77** FOMM → Wav2Lip |
| Same features on a non-cardiac band, 3.5–6 Hz (control) | 0.57–0.61, close to chance, so the signal really is the pulse |
| Median inter-region pulse correlation | 0.21 real vs 0.08 fake |
| Heart rate on UBFC-rPPG, 16 subjects (CHROM) | median error 2.5 bpm, mean 9.75 bpm |
| Unseen 2024 generator (LivePortrait, synthetic face) | flagged as fake on every verdict |

All evaluation is leave-one-subject-out. Full write-ups are in
[`pulse/results/`](pulse/results/), and the judge deck is
[`pulse/deck/challenge37_deck.pdf`](pulse/deck/challenge37_deck.pdf).

## Quick start: the live detector

It needs only Python, to serve the page, and a browser.

```powershell
cd pulse/web
python -m http.server 8000
```

Open <http://localhost:8000/detector_react.html> and press **Start camera**. Or
press **Upload video** and pick a clip from [`pulse/demo/`](pulse/demo/), which
holds a LivePortrait deepfake of a StyleGAN face, not of a real person. After
about 10 s, each face gets a verdict (**Authentic**, **Uncertain** or
**Likely synthetic**), plus its heart rate, signal quality and the three region pulse
waveforms.

The camera only works in a secure context: `localhost`, or HTTPS (for example a
Cloudflare quick tunnel) when testing on a phone.

## How it works

```
camera ─► MediaPipe face landmarks ─► 3 skin regions (forehead, L/R cheek)
       ─► POS rPPG per region ─► band-pass 0.7–3 Hz (42–180 bpm)
       ─► 10 s window: pairwise correlation, per-region HR spread, SNR
       ─► verdict
```

- **POS** (Wang et al., 2017) normalises each colour channel. It then projects
  RGB onto a plane orthogonal to skin tone, which cancels lighting and motion
  but keeps the blood-volume signal.
- Each region keeps **its own** pulse signal; they are never averaged. A real
  heart drives all three in sync. On a fake, each "pulse" is mostly unrelated
  noise.
- There are two scoring engines:
  - **On-device** (default): coherence against a threshold. Nothing leaves the
    browser.
  - **GPU backend** (optional): a FastAPI service running the trained
    logistic-regression classifier on the same features as in training. The
    verdict is the mean of the last 15 window probabilities. If the backend
    stops answering, the page falls back to on-device scoring.

## Repository layout

| Path | Contents |
|---|---|
| [`pulse/web/`](pulse/web/) | Browser apps: `detector_react.html` (Pulseproof, React), `detector.html` (vanilla detector), `index.html` (multi-face heart-rate demo) |
| [`pulse/src/`](pulse/src/) | Offline pipeline: fake generation, region extraction, features (`features_core.py`), evaluation (`eval_auc.py`), neural-rPPG experiments |
| [`pulse/server/`](pulse/server/) | GPU backend (`app.py`), launch/stop scripts, [run guide](pulse/server/README.md) |
| [`pulse/results/`](pulse/results/) | Evaluation write-ups (AUC, HR-MAE, the negative neural-rPPG result) |
| [`pulse/deck/`](pulse/deck/) | Beamer slides (`.tex` + compiled `.pdf`) |
| [`pulse/demo/`](pulse/demo/) | Synthetic face and its two demo deepfake clips |
| [`pulse/server_archive/`](pulse/server_archive/) | Outputs saved from the GPU server: trained models (`detector_*.joblib`), feature CSVs, manifest, extra scripts |
| [`lipreader/src/`](lipreader/src/) | Early spike for a different challenge (Auto-AVSR lip reading), dropped when we pivoted |

## Reproducing the evaluation

The offline pipeline ran on a JupyterHub GPU server (RTX 5080) and is **not
runnable as-is on another machine**:

- The scripts hard-code the server's NAS paths.
- They need datasets and generators that aren't in the repo:
  - UBFC-rPPG (DATASET_2)
  - FOMM, Wav2Lip and LivePortrait
  - the PURE-trained PhysNet from rPPG-Toolbox

The order was:

```
make_fakes.py → extract_regions.py → coherence_features.py [--band cardiac|control]
             → eval_auc.py [--compare] [--save-final]
```

You don't need to rerun anything to check the numbers. The computed features
are in [`pulse/server_archive/fakes_out/`](pulse/server_archive/fakes_out/), and
the trained models are in `pulse/server_archive/server/`.

## Limitations

- It's one strong signal, not proof. Poor light, heavy motion, strong video
  compression and darker or made-up skin all weaken the pulse.
- Mouth-only fakes that leave the original forehead skin untouched are the
  hardest case.
- A neural rPPG front end (PhysNet) was tested and made results **worse** (AUC
  0.77 vs 0.83, HR-MAE 20.8 vs 9.75 bpm). See
  [`auc_deepfake_neural.md`](pulse/results/auc_deepfake_neural.md).
- Demo deepfakes use only synthetic faces. The benchmark is built from open data.

## License

[MIT](LICENSE)

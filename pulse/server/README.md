# Pulseproof GPU backend

FastAPI service on the RTX 5080 server that scores faces with the **trained
Phase-2 classifier**. It uses the same face geometry (`face_geom.py`) and
features (`features_core.py`) the classifier was trained on. It also serves the
web app, so one public URL gives you both the page and the API.

## Run it (from the laptop, project root, Git Bash)

```bash
PY=lipreader/.venv/Scripts/python.exe
TOK=<path to your JupyterHub token file>
HUB=http://100.64.0.3:8000          # needs Tailscale up to start/stop

$PY pulse/src/jhub_exec.py $HUB $TOK < pulse/server/launch.py   # prints PUBLIC_URL
$PY pulse/src/jhub_exec.py $HUB $TOK < pulse/server/stop.py     # stop it after the demo
```

Open `<PUBLIC_URL>/detector_react.html` on any device (phone included). The page
detects that it's being served by the backend and switches to **GPU backend**
mode by itself. From a page served elsewhere, paste the URL in **Advanced → GPU
backend** and press **Test**. If the backend stops answering, the page falls back
to on-device scoring and shows a banner.

The quick-tunnel URL is public but unguessable, and it changes on every launch.
Only keep it running while you test or demo.

## What it serves

| file on the server (`/mnt/nas500/anastasia_danu_pulse/server/`) | role |
|---|---|
| `app.py` | API (`/api/health`, `/api/analyze`) + static web app |
| `detector_pos.joblib` | **served by default**: POS features + logistic regression |
| `detector_neural.joblib` | PhysNet-reference model, kept for reference (`PULSE_MODEL=detector_neural.joblib`) |
| `web/` | copy of `pulse/web` |

Verdict = **mean of the last 15 window probabilities**. That's the clip-level
protocol behind the held-out cross-generator AUC (0.83 W2L→FOMM, 0.77
FOMM→W2L). A single 10 s window is noisier (pooled out-of-fold window AUC 0.70).
The cutoff defaults to the operating point chosen on out-of-fold scores (0.46).

## Why not the neural model

PURE-pretrained PhysNet was tested as a neural rPPG front-end and made things
worse on this data: neural-reference features at chance, combined cross-gen clip
AUC 0.773 vs 0.832 for POS alone, and whole-video HR-MAE 20.8 bpm vs CHROM 9.75.
See `pulse/results/auc_deepfake_neural.md` and `hr_mae_neural.md`.

## Functional test (server-side, simulates the browser)

```bash
# after launch.py, with the printed port:
genvenv/bin/python server/test_backend.py <port>
```

It checks plumbing and latency (~80 ms per 1 s batch), not accuracy. Its clips
are in the final model's training set.

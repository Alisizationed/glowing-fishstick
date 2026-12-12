#!/usr/bin/env python3
"""Pulseproof GPU backend: neural rPPG + trained coherence classifier.

Serves the web app (pulse/web, copied to ./web) and the API on one origin.

  GET  /api/health    model + GPU status, operating point
  POST /api/analyze   multipart: session, face, ts (JSON list, seconds),
                      frames (JPEG face crops with margin, in time order)

Every incoming crop goes through face_geom.process_frame, the same per-frame
code that built the training data. Once a face has 10 s buffered, the last
10 s are resampled to 30 fps and features_core.window_features + the saved
classifier produce the verdict. The served model is detector_pos.joblib by
default (the held-out winner); PhysNet runs only if PULSE_MODEL selects a
model that uses neural features (detector_neural.joblib, kept for reference).
Training and serving share all of this code, so the live features match what
the model was trained on.

Run (server): genvenv/bin/python -m uvicorn app:app --host 127.0.0.1 --port <p>
"""
import json, os, sys, threading, time
from collections import deque

W = "/mnt/nas500/anastasia_danu_pulse"
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, W)

import numpy as np
import cv2
import joblib
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from face_geom import process_frame
from features_core import REGIONS, REF_FEATS, window_features

FPS = 30.0
WIN_SEC = 10.0
WLEN = int(WIN_SEC * FPS)
BAND = (0.7, 3.0)
KEEP_SEC = 12.0
SESSION_TTL = 60.0
MAX_FRAMES_PER_CALL = 90
MAX_FRAME_BYTES = 300_000
MAX_BUFFERS = 40
MIN_ANALYZE_GAP = 0.8

# Which trained model to serve: detector_pos.joblib (default; the held-out
# winner) or detector_neural.joblib. PhysNet only loads if the model uses it.
MODEL_FILE = os.environ.get("PULSE_MODEL", "detector_pos.joblib")
MODEL = joblib.load(os.path.join(HERE, MODEL_FILE))
PIPE, META = MODEL["pipeline"], MODEL["meta"]
FEATS, THRESH = META["feats"], float(META["threshold"])
USE_NEURAL = any(f in REF_FEATS for f in FEATS)
ENGINE_LABEL = META.get("engine_label", "GPU backend")

import torch
GPU = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
if USE_NEURAL:
    import neural_rppg
    neural_rppg._load()
INFER_LOCK = threading.Lock()
BUF_LOCK = threading.Lock()


class FaceBuffer:
    def __init__(self):
        self.samples = deque()          # (t, face72, {region: rgb})
        self.box = None
        self.last_seen = time.time()
        self.last_analyzed = 0.0
        self.last_result = None
        # clip-level score = mean of recent window scores (the evaluated protocol:
        # clip AUC 0.83/0.77 averages window probabilities; single windows are noisy)
        self.p_hist = deque(maxlen=15)

    def add(self, t, bgr):
        self.box, face72, means = process_frame(bgr, self.box)
        self.samples.append((t, face72, means))
        while self.samples and self.samples[-1][0] - self.samples[0][0] > KEEP_SEC:
            self.samples.popleft()
        self.last_seen = time.time()

    def span(self):
        return self.samples[-1][0] - self.samples[0][0] if len(self.samples) > 1 else 0.0


BUFFERS = {}


def _evict():
    now = time.time()
    for k in [k for k, b in BUFFERS.items() if now - b.last_seen > SESSION_TTL]:
        del BUFFERS[k]


def _resample(samples):
    """Nearest-neighbour onto a uniform 30 fps grid over the last 10 s."""
    ts = np.array([s[0] for s in samples])
    grid = ts[-1] - WIN_SEC + (np.arange(WLEN) + 1) / FPS
    idx = np.clip(np.searchsorted(ts, grid), 0, len(ts) - 1)
    prev = np.clip(idx - 1, 0, len(ts) - 1)
    idx = np.where(np.abs(ts[prev] - grid) < np.abs(ts[idx] - grid), prev, idx)
    picked = [samples[i] for i in idx]
    faces, last = [], None
    for _, f, _ in picked:
        f = f if f is not None else last
        faces.append(f)
        last = f if f is not None else last
    if faces[0] is None:
        first = next((f for f in faces if f is not None), None)
        if first is None:
            return None, None
        faces = [first if f is None else f for f in faces]
    rgb = {r: np.array([p[2][r] for p in picked], np.float64) for r in REGIONS}
    return faces, rgb


def _tail(x, sec=4.0):
    n = int(sec * FPS)
    return [round(float(v), 4) for v in np.asarray(x)[-n:]]


def analyze(buf):
    if buf.span() < WIN_SEC * 0.97:
        return {"state": "idle", "progress": round(min(100.0, buf.span() / WIN_SEC * 100), 1)}
    faces, rgb = _resample(list(buf.samples))
    if faces is None:
        return {"state": "idle", "progress": 100.0, "note": "no face found in crops"}
    ref = None
    if USE_NEURAL:
        with INFER_LOCK:
            ref = neural_rppg.infer(faces)
    row, seg, refbp = window_features(rgb, FPS, *BAND, ref_bvp=ref, wlen=WLEN)
    if row is None:
        return {"state": "idle", "progress": 100.0, "note": "skin signal too weak"}
    x = np.array([[row[f] for f in FEATS]])
    if not np.all(np.isfinite(x)):
        return {"state": "idle", "progress": 100.0, "note": "non-finite features"}
    p_window = float(PIPE.predict_proba(x)[0, 1])
    buf.p_hist.append(p_window)
    p_fake = float(np.mean(buf.p_hist))
    state = "fake" if p_fake >= THRESH + 0.1 else "real" if p_fake <= THRESH - 0.1 else "warn"
    out = {
        "state": state, "p_fake": p_fake, "p_window": p_window, "n_windows": len(buf.p_hist),
        "pReal": 1.0 - p_fake, "threshold": THRESH,
        "coh": row["mean_corr"], "coh_label": "Pulse coherence across regions",
        "coh_pos": row["mean_corr"], "hr": row["_hr"], "hrStd": row["hr_std"],
        "snr": row["snr_mean"], "wave": {r: _tail(seg[r]) for r in REGIONS},
        "engine": ENGINE_LABEL, "model": META.get("model", "pos"),
    }
    if USE_NEURAL:
        out.update({"coh": row["mean_ref_corr"], "coh_label": "Agreement with neural pulse",
                    "hr_ref": row["hr_ref"], "snr_ref": row["snr_ref"]})
        out["wave"]["ref"] = _tail(refbp)
    return out


app = FastAPI(title="Pulseproof backend")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                   allow_headers=["*"])


@app.get("/api/health")
def health():
    return {"ok": True, "gpu": GPU, "rppg": META["rppg"], "model": META.get("model", "pos"),
            "engine": ENGINE_LABEL, "threshold": THRESH, "oof_auc": META.get("oof_auc"),
            "feats": FEATS, "buffers": len(BUFFERS)}


@app.post("/api/analyze")
def api_analyze(session: str = Form(...), face: int = Form(0), ts: str = Form(...),
                frames: list[UploadFile] = File(...)):
    if len(session) > 64 or not (0 <= face < 8):
        raise HTTPException(400, "bad session/face")
    try:
        times = [float(t) for t in json.loads(ts)]
    except Exception:
        raise HTTPException(400, "ts must be a JSON list of seconds")
    if len(frames) > MAX_FRAMES_PER_CALL or len(times) != len(frames):
        raise HTTPException(400, "frames/ts mismatch or too many frames")
    key = (session, face)
    with BUF_LOCK:
        _evict()
        if key not in BUFFERS:
            if len(BUFFERS) >= MAX_BUFFERS:
                raise HTTPException(503, "server busy")
            BUFFERS[key] = FaceBuffer()
        buf = BUFFERS[key]
    for t, up in zip(times, frames):
        data = up.file.read(MAX_FRAME_BYTES + 1)
        if len(data) > MAX_FRAME_BYTES:
            raise HTTPException(413, "frame too large")
        bgr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None:
            buf.add(t, bgr)
    now = time.time()
    if buf.last_result is None or now - buf.last_analyzed >= MIN_ANALYZE_GAP \
            or buf.last_result.get("state") == "idle":
        buf.last_result = analyze(buf)
        buf.last_analyzed = now
    return buf.last_result


web_dir = os.path.join(HERE, "web")
if os.path.isdir(web_dir):
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")

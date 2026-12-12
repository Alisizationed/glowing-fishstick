#!/usr/bin/env python3
"""Functional test of the live backend: simulate the browser on the server.

Per clip: Haar face box per frame -> square crop with margin -> 192 px JPEG,
posted in 1 s batches to /api/analyze with timestamps, like the web app does.
Prints the last verdict. Clips here are part of the final model's training
set, so this checks plumbing and latency, NOT accuracy (see auc_deepfake_neural.md).

Usage (server, genvenv): python test_backend.py <port>
"""
import io, json, sys, time, urllib.request, uuid
import numpy as np
import cv2

W = "/mnt/nas500/anastasia_danu_pulse"
sys.path.insert(0, W)
from extract_regions import detect_box

PORT = int(sys.argv[1])
URL = f"http://127.0.0.1:{PORT}/api/analyze"


def post(session, ts, jpgs):
    b = uuid.uuid4().hex
    parts = []
    for k, v in (("session", session), ("face", "0"), ("ts", json.dumps(ts))):
        parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode())
    for i, j in enumerate(jpgs):
        parts.append(f"--{b}\r\nContent-Disposition: form-data; name=\"frames\"; filename=\"f{i}.jpg\"\r\n"
                     f"Content-Type: image/jpeg\r\n\r\n".encode() + j + b"\r\n")
    parts.append(f"--{b}--\r\n".encode())
    req = urllib.request.Request(URL, data=b"".join(parts),
                                 headers={"Content-Type": f"multipart/form-data; boundary={b}"})
    t0 = time.time()
    r = json.loads(urllib.request.urlopen(req, timeout=60).read())
    return r, time.time() - t0


def run(gen, subj):
    m = next(x for x in json.load(open(f"{W}/fakes_out/manifest.json"))
             if x["generator"] == gen and x["subject"] == subj)
    cap = cv2.VideoCapture(m["path"])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    session, box, batch, ts, i, res, lat = uuid.uuid4().hex[:10], None, [], [], 0, None, []
    while i < int(28 * fps):
        ok, fr = cap.read()
        if not ok:
            break
        box = detect_box(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), box)
        if box is not None:
            x, y, w, h = box
            s = max(w, h) * 1.9
            cx, cy = x + w / 2, y + h / 2
            M = np.float32([[192 / s, 0, 96 - cx * 192 / s], [0, 192 / s, 96 - cy * 192 / s]])
            crop = cv2.warpAffine(fr, M, (192, 192), borderValue=(0, 0, 0))
            batch.append(cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 78])[1].tobytes())
            ts.append(round(i / fps, 4))
        i += 1
        if len(batch) >= int(fps):
            res, dt = post(session, ts, batch)
            lat.append(dt)
            batch, ts = [], []
    keys = ("state", "p_fake", "p_window", "n_windows", "coh", "hrStd", "snr")
    print(f"{gen:8s} {subj:10s} -> " + ", ".join(f"{k}={res.get(k):.3f}" if isinstance(res.get(k), float)
                                                else f"{k}={res.get(k)}" for k in keys if k in res)
          + f" | median latency {np.median(lat)*1000:.0f} ms", flush=True)


if __name__ == "__main__":
    for gen in ("none", "fomm", "wav2lip"):
        for subj in ("subject5", "subject12", "subject17"):
            run(gen, subj)

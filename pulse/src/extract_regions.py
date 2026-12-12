#!/usr/bin/env python3
"""M2a - per-region skin-mean RGB traces for every clip in the manifest.

For each clip: track the face (Haar), carve three sub-ROIs by face-box
proportion (forehead, left cheek, right cheek), skin-mask each (YCrCb), and
record the spatial-mean R,G,B per region per frame. Works for both the wide
real/fakeA framing and the 256x256 FOMM crop because ROIs are relative to the
detected box. Caches one .npz per clip.

Output npz keys: fps, t (frames), and for region in {fh,lc,rc}: <region> (T,3)
plus <region>_n (valid-pixel count per frame).

Usage (server): python extract_regions.py [--manifest .../manifest.json]
"""
import argparse, json, os
import numpy as np
import cv2

W = "/mnt/nas500/anastasia_danu_pulse"
CACHE = f"{W}/fakes_out/region_cache"

# ROI boxes as fractions of the face box (x0,x1,y0,y1)
ROIS = {
    "fh": (0.30, 0.70, 0.04, 0.20),   # forehead
    "lc": (0.12, 0.36, 0.55, 0.82),   # left cheek
    "rc": (0.64, 0.88, 0.55, 0.82),   # right cheek
}
_cascade = None


def cascade():
    global _cascade
    if _cascade is None:
        _cascade = cv2.CascadeClassifier(
            cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return _cascade


def detect_box(gray, prev):
    faces = cascade().detectMultiScale(gray, 1.2, 5, minSize=(60, 60))
    if len(faces) == 0:
        return prev
    x, y, w, h = sorted(faces, key=lambda f: f[2] * f[3])[-1]
    if prev is None:
        return (x, y, w, h)
    # exponential smoothing to steady the box
    px, py, pw, ph = prev
    a = 0.6
    return (int(a * x + (1 - a) * px), int(a * y + (1 - a) * py),
            int(a * w + (1 - a) * pw), int(a * h + (1 - a) * ph))


def skin_mean(patch):
    """mean R,G,B over skin pixels of a BGR patch; (nan if too few)."""
    if patch.size == 0:
        return np.array([np.nan, np.nan, np.nan]), 0
    ycrcb = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
    Y, Cr, Cb = ycrcb[..., 0], ycrcb[..., 1], ycrcb[..., 2]
    mask = (Cr >= 133) & (Cr <= 173) & (Cb >= 77) & (Cb <= 127) & (Y >= 80)
    n = int(mask.sum())
    if n < 20:
        return np.array([np.nan, np.nan, np.nan]), n
    bgr = patch[mask].astype(np.float64).mean(axis=0)   # B,G,R
    return bgr[::-1], n                                   # -> R,G,B


def extract(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = {r: [] for r in ROIS}
    cnt = {r: [] for r in ROIS}
    box = None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
        box = detect_box(gray, box)
        if box is None:
            for r in ROIS:
                out[r].append([np.nan] * 3); cnt[r].append(0)
            continue
        x, y, w, h = box
        for r, (fx0, fx1, fy0, fy1) in ROIS.items():
            x0, x1 = int(x + fx0 * w), int(x + fx1 * w)
            y0, y1 = int(y + fy0 * h), int(y + fy1 * h)
            x0, y0 = max(0, x0), max(0, y0)
            m, n = skin_mean(fr[y0:y1, x0:x1])
            out[r].append(m); cnt[r].append(n)
    cap.release()
    res = {"fps": float(fps), "t": len(out["fh"])}
    for r in ROIS:
        res[r] = np.asarray(out[r], np.float64)
        res[r + "_n"] = np.asarray(cnt[r], np.int32)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=f"{W}/fakes_out/manifest.json")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    os.makedirs(CACHE, exist_ok=True)
    man = json.load(open(a.manifest))
    for i, m in enumerate(man):
        key = f"{m['generator']}_{m['subject']}"
        dst = f"{CACHE}/{key}.npz"
        if os.path.exists(dst) and not a.force:
            print(f"[{i+1}/{len(man)}] skip {key}", flush=True); continue
        try:
            res = extract(m["path"])
            np.savez_compressed(dst, **res)
            fh = res["fh"]
            valid = int(np.isfinite(fh[:, 0]).sum())
            print(f"[{i+1}/{len(man)}] {key}: {res['t']} fr @ {res['fps']:.1f}fps, "
                  f"fh valid {valid}", flush=True)
        except Exception as e:
            print(f"[{i+1}/{len(man)}] {key} ERROR {e}", flush=True)
    print("DONE region extraction ->", CACHE, flush=True)


if __name__ == "__main__":
    main()

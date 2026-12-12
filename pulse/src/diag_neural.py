#!/usr/bin/env python3
"""Diagnose the weak neural reference before changing anything.

Two hypotheses, checked on 30 s clips:
  H1 box jitter: per-frame Haar box shifts poison PhysNet's frame-difference
     input. Compare neural HR error (real clips) with the per-frame box vs a
     static box (median box over the window, as rPPG-Toolbox does).
  H2 phase/polarity: zero-lag Pearson misses a shared but offset pulse.
     Compare zero-lag corr vs max |cross-corr| within +-0.5 s, real vs fake.
"""
import glob, json, sys
import numpy as np
import cv2

W = "/mnt/nas500/anastasia_danu_pulse"
sys.path.insert(0, W)
from extract_regions import detect_box, ROIS, skin_mean
from face_geom import face_square
from features_core import bandpassed, hr_snr, region_bvps, REGIONS
from neural_rppg import infer

LO, HI, SEC = 0.7, 3.0, 10


def frames_and_boxes(path, n):
    cap = cv2.VideoCapture(path); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    frs, boxes, box = [], [], None
    while len(frs) < n:
        ok, fr = cap.read()
        if not ok: break
        box = detect_box(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), box)
        if box is None: continue
        frs.append(fr); boxes.append(box)
    cap.release()
    return frs, boxes, fps


def crops(frs, boxes):
    out = []
    for fr, b in zip(frs, boxes):
        x0, y0, x1, y1 = face_square(b, fr.shape)
        out.append(cv2.cvtColor(cv2.resize(fr[y0:y1, x0:x1], (72, 72), interpolation=cv2.INTER_AREA),
                                cv2.COLOR_BGR2RGB))
    return out


def lagcorr(a, b, maxlag):
    best = 0.0
    for L in range(-maxlag, maxlag + 1):
        x, y = (a[L:], b[:len(b) - L]) if L >= 0 else (a[:L], b[-L:])
        c = np.corrcoef(x, y)[0, 1]
        if np.isfinite(c) and abs(c) > abs(best): best = c
    return abs(best)


man = json.load(open(f"{W}/fakes_out/manifest.json"))
gt = {}
for s in sorted({m["subject"] for m in man}):
    p = glob.glob(f"{W}/vids/{s}/**/ground_truth.txt", recursive=True)
    if p: gt[s] = float(np.mean([list(map(float, l.split())) for l in open(p[0]) if l.strip()][1][:300]))
rows = []
for m in man:
    frs, boxes, fps = frames_and_boxes(m["path"], int(SEC * 30))
    if len(frs) < 280: continue
    jit = float(np.median(np.abs(np.diff(np.array(boxes)[:, :2], axis=0)).sum(1)))
    med = tuple(int(v) for v in np.median(np.array(boxes), axis=0))
    ref_dyn = bandpassed(infer(crops(frs, boxes)), fps, LO, HI)
    ref_sta = bandpassed(infer(crops(frs, [med] * len(frs))), fps, LO, HI)
    rgb = {r: [] for r in REGIONS}
    for fr, (x, y, w, h) in zip(frs, boxes):
        for r, (fx0, fx1, fy0, fy1) in ROIS.items():
            mm, _ = skin_mean(fr[max(0, int(y + fy0 * h)):int(y + fy1 * h), max(0, int(x + fx0 * w)):int(x + fx1 * w)])
            rgb[r].append(mm)
    seg = region_bvps({r: np.array(v) for r, v in rgb.items()}, fps, LO, HI)
    if seg is None: continue
    row = {"label": m["label"], "gen": m["generator"], "subj": m["subject"], "jitter_px": jit}
    for tag, ref in (("dyn", ref_dyn), ("sta", ref_sta)):
        row[f"hr_{tag}"] = hr_snr(ref, fps, LO, HI)[0]
        row[f"z_{tag}"] = float(np.mean([np.corrcoef(seg[r], ref)[0, 1] for r in REGIONS]))
        row[f"lag_{tag}"] = float(np.mean([lagcorr(seg[r], ref, int(0.5 * fps)) for r in REGIONS]))
    rows.append(row)
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}, flush=True)

import pandas as pd
df = pd.DataFrame(rows)
df.to_csv(f"{W}/diag_neural.csv", index=False)
real = df[df.label == "real"].copy()
real["gt_hr"] = real.subj.map(gt)
for tag in ("dyn", "sta"):
    e = (real[f"hr_{tag}"] - real["gt_hr"]).abs()
    print(f"H1 neural HR |err| real, {tag}: median={e.median():.1f} MAE={e.mean():.1f} within5={int((e<=5).sum())}/{len(e)}")
print("H2 medians by class:")
print(df.groupby(["label", "gen"])[["jitter_px", "z_dyn", "lag_dyn", "z_sta", "lag_sta"]].median().round(3).to_string())
from sklearn.metrics import roc_auc_score
y = (df.label == "fake").astype(int)
for c in ("z_dyn", "lag_dyn", "z_sta", "lag_sta"):
    print(f"single-feature AUC (lower=fake) {c}: {roc_auc_score(y, -df[c]):.3f}")

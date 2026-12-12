#!/usr/bin/env python3
"""HR-MAE of the PhysNet (PURE-pretrained) whole-face BVP on UBFC-rPPG.

Same protocol as the Phase-1 POS/CHROM write-up (hr_mae_ubfc.md): whole video,
Haar face track, BVP over the full clip, band-pass 0.7-3 Hz, FFT peak; reference
= mean ground-truth HR (ground_truth.txt line 2). Cross-dataset: the model was
trained on PURE, never on UBFC.

Usage (server, genvenv): python hr_mae_neural.py  -> hr_mae_neural.md
"""
import glob, json, os, sys
import numpy as np
import cv2

W = "/mnt/nas500/anastasia_danu_pulse"
sys.path.insert(0, W)
from face_geom import process_frame, fill_faces
from features_core import bandpassed, hr_snr
from neural_rppg import infer

LO, HI = 0.7, 3.0
# Phase-1 CHROM estimate and its published error (hr_mae_ubfc.md), kept verbatim
CHROM = {3: 99.1, 4: 111.0, 5: 99.9, 8: 111.2, 9: 105.6, 10: 119.5, 11: 127.0, 12: 65.1,
         13: 109.5, 14: 75.7, 15: 115.7, 16: 92.5, 17: 82.0, 18: 124.2, 20: 131.4, 22: 105.9}
CHROM_ERR = {3: -2.1, 4: -1.2, 5: 1.7, 8: 0.0, 9: -2.6, 10: 9.7, 11: 30.8, 12: -0.9,
             13: 2.4, 14: -4.7, 15: -0.1, 16: 0.7, 17: -3.4, 18: 20.4, 20: 71.2, 22: 4.1}


def run(subj):
    vid = glob.glob(f"{W}/vids/{subj}/**/vid.avi", recursive=True)[0]
    gtp = glob.glob(f"{os.path.dirname(vid)}/**/ground_truth.txt", recursive=True) or \
          glob.glob(f"{W}/vids/{subj}/**/ground_truth.txt", recursive=True)
    cap = cv2.VideoCapture(vid)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    faces, box = [], None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        box, f72, _ = process_frame(fr, box)
        faces.append(f72)
    cap.release()
    bvp = bandpassed(infer(fill_faces(faces)), fps, LO, HI)
    hr, snr = hr_snr(bvp, fps, LO, HI)
    rows = [list(map(float, l.split())) for l in open(gtp[0]) if l.strip()]
    ref = float(np.mean(rows[1]))
    return ref, hr, snr, len(faces)


def main():
    subs = sorted({m["subject"] for m in json.load(open(f"{W}/fakes_out/manifest.json"))},
                  key=lambda s: int(s[7:]))
    res = []
    for s in subs:
        ref, hr, snr, n = run(s)
        res.append((int(s[7:]), ref, hr, snr))
        print(f"{s}: ref={ref:.1f} physnet={hr:.1f} err={hr-ref:+.1f} snr={snr:.2f} ({n} fr)", flush=True)
    a = np.array([[r[1], r[2]] for r in res])
    e = a[:, 1] - a[:, 0]
    ec = np.array([CHROM_ERR[r[0]] for r in res])
    L = ["# HR-MAE: PhysNet (PURE-pretrained) vs CHROM on UBFC-rPPG\n",
         "Same protocol as hr_mae_ubfc.md (whole video, FFT peak, mean GT HR). "
         "PhysNet was trained on PURE only (cross-dataset), so this is a fair "
         "generalization number.\n",
         "| Method | MAE (bpm) | RMSE (bpm) | median \\|err\\| (bpm) | within 5 bpm |",
         "|---|---|---|---|---|",
         f"| PhysNet (PURE) | {np.abs(e).mean():.2f} | {np.sqrt((e**2).mean()):.2f} | "
         f"{np.median(np.abs(e)):.2f} | {int((np.abs(e)<=5).sum())}/{len(e)} |",
         f"| CHROM (Phase 1) | {np.abs(ec).mean():.2f} | {np.sqrt((ec**2).mean()):.2f} | "
         f"{np.median(np.abs(ec)):.2f} | {int((np.abs(ec)<=5).sum())}/{len(ec)} |",
         "\n| subj | ref | PhysNet | err | CHROM | err |", "|---|---|---|---|---|---|"]
    for (sid, ref, hr, snr), ce in zip(res, ec):
        L.append(f"| {sid} | {ref:.1f} | {hr:.1f} | {hr-ref:+.1f} | {CHROM[sid]:.1f} | {ce:+.1f} |")
    open(f"{W}/hr_mae_neural.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L[3:6]))


if __name__ == "__main__":
    main()

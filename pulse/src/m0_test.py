#!/usr/bin/env python3
"""M0 gate: does PURE-PhysNet give a usable pulse on our crops?

Real UBFC clips only (the variant choice must not peek at fakes). For each
subject: whole-face crop (Haar box x1.5, the toolbox's own framing) and the
three training ROIs -> PhysNet BVP -> HR/SNR vs UBFC ground truth, next to the
POS forehead HR from the existing region cache.
"""
import glob, os, sys
import numpy as np
import cv2

W = "/mnt/nas500/anastasia_danu_pulse"
sys.path.insert(0, W)
from extract_regions import detect_box, ROIS
from coherence_features import bandpassed, hr_snr, pos_bvp, interp_nan
from neural_rppg import infer

LO, HI, SEC = 0.7, 3.0, 30


def gt_hr(subj_dir, nframes, fps):
    for name in ("ground_truth.txt", "gtdump.xmp"):
        hits = glob.glob(f"{subj_dir}/**/{name}", recursive=True)
        if hits:
            p = hits[0]
            if name == "ground_truth.txt":
                rows = [list(map(float, l.split())) for l in open(p) if l.strip()]
                hr = np.array(rows[1])[:nframes]
                return float(np.mean(hr)), p
    return None, None


def square(box, coef, W_, H_):
    x, y, w, h = box
    cx, cy, s = x + w / 2, y + h / 2, max(w, h) * coef
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    return x0, y0, int(min(W_, cx + s / 2)), int(min(H_, cy + s / 2))


def run(subj):
    vids = glob.glob(f"{W}/vids/{subj}/**/vid.avi", recursive=True)
    if not vids:
        print(subj, "no video"); return
    cap = cv2.VideoCapture(vids[0])
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(SEC * fps)
    crops = {"face": [], "fh": [], "lc": [], "rc": []}
    box = None
    while len(crops["face"]) < n:
        ok, fr = cap.read()
        if not ok:
            break
        box = detect_box(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), box)
        if box is None:
            continue
        rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
        H_, W_ = rgb.shape[:2]
        x0, y0, x1, y1 = square(box, 1.5, W_, H_)
        crops["face"].append(rgb[y0:y1, x0:x1])
        x, y, w, h = box
        for r, (fx0, fx1, fy0, fy1) in ROIS.items():
            a0, a1 = max(0, int(x + fx0 * w)), int(x + fx1 * w)
            b0, b1 = max(0, int(y + fy0 * h)), int(y + fy1 * h)
            crops[r].append(rgb[b0:b1, a0:a1])
    cap.release()
    gt, gtp = gt_hr(os.path.dirname(vids[0]), len(crops["face"]), fps)
    out = {}
    for k, c in crops.items():
        bvp = bandpassed(infer(c), fps, LO, HI)
        hr, snr = hr_snr(bvp, fps, LO, HI)
        out[k] = (bvp, hr, snr)
    corr = np.mean([np.corrcoef(out[a][0], out[b][0])[0, 1]
                    for a, b in (("fh", "lc"), ("fh", "rc"), ("lc", "rc"))])
    # POS forehead HR from the existing cache, same 30 s
    pos_hr = float("nan")
    npz = f"{W}/fakes_out/region_cache/none_{subj}.npz"
    if not os.path.exists(npz):
        cand = glob.glob(f"{W}/fakes_out/region_cache/*_{subj}.npz")
        npz = next((c for c in cand if "real" in c or "none" in c), None)
    if npz and os.path.exists(npz):
        d = np.load(npz)
        rgb = interp_nan(d["fh"][:n])
        if rgb is not None:
            pos_hr, _ = hr_snr(bandpassed(pos_bvp(rgb, fps), fps, LO, HI), fps, LO, HI)
    line = " ".join(f"{k}={v[1]:5.1f}/{v[2]:.2f}" for k, v in out.items())
    print(f"{subj}: GT={gt if gt is None else round(gt,1)}  POS_fh={pos_hr:5.1f}  "
          f"neural HR/SNR {line}  region_corr={corr:.3f}  frames={len(crops['face'])}",
          flush=True)
    if gtp is None:
        print("   (no GT found; files:", os.listdir(os.path.dirname(vids[0]))[:10], ")")


if __name__ == "__main__":
    for s in (sys.argv[1:] or ["subject1", "subject3", "subject5"]):
        run(s)

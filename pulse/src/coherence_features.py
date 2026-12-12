#!/usr/bin/env python3
"""M2b - pulse-coherence features per 10 s window (5 s hop).

All math lives in features_core.py (shared with the live backend).

--bvp pos     (default) original Phase-2 set from region_cache/*.npz
              -> features.csv / features_control.csv
--bvp neural  POS region set + PhysNet whole-face reference features from
              region_bvp_cache/*.npz -> features_neural.csv / features_neural_control.csv

--band cardiac (0.7-3 Hz) is the real feature set; --band control (3.5-6 Hz,
supra-cardiac) is the provenance control: if a classifier still separates
real/fake there, it isn't using pulse.

Usage (server): python coherence_features.py [--bvp pos|neural] [--band cardiac|control]
"""
import argparse, glob, json, os, sys

W = "/mnt/nas500/anastasia_danu_pulse"
sys.path.insert(0, W)
import numpy as np
from features_core import BANDS, REGIONS, POS_FEATS, REF_FEATS, window_features

OUT = f"{W}/fakes_out"
CACHES = {"pos": f"{OUT}/region_cache", "neural": f"{OUT}/region_bvp_cache"}
WIN, HOP = 10.0, 5.0


def clip_rows(d, lo, hi, use_ref):
    fps, T = float(d["fps"]), int(d["t"])
    wlen, hlen = int(WIN * fps), int(HOP * fps)
    if use_ref:
        starts, refs = list(d["starts"]), d["ref"]
    else:
        starts, refs = list(range(0, max(1, T - wlen + 1), hlen)), None
    rows = []
    for wi, s in enumerate(starts):
        rgb = {r: d[r][s:s + wlen] for r in REGIONS}
        ref = refs[wi] if use_ref else None
        row, _, _ = window_features(rgb, fps, lo, hi, ref_bvp=ref, wlen=wlen)
        if row is not None:
            rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--band", choices=list(BANDS), default="cardiac")
    ap.add_argument("--bvp", choices=list(CACHES), default="pos")
    ap.add_argument("--manifest", default=f"{OUT}/manifest.json")
    a = ap.parse_args()
    lo, hi = BANDS[a.band]
    use_ref = a.bvp == "neural"
    man = {f"{m['generator']}_{m['subject']}": m for m in json.load(open(a.manifest))}
    feat_cols = POS_FEATS + ["hr_fh"] + (REF_FEATS + ["hr_ref"] if use_ref else [])
    stem = "features" + ("_neural" if use_ref else "") + ("" if a.band == "cardiac" else "_control")
    dst = f"{OUT}/{stem}.csv"
    nrows = 0
    with open(dst, "w") as fo:
        fo.write(",".join(["subject", "label", "generator", "window"] + feat_cols) + "\n")
        for npzf in sorted(glob.glob(f"{CACHES[a.bvp]}/*.npz")):
            key = os.path.splitext(os.path.basename(npzf))[0]
            if key not in man:
                continue
            m = man[key]
            for wi, row in enumerate(clip_rows(np.load(npzf), lo, hi, use_ref)):
                vals = [m["subject"], m["label"], m["generator"], wi] + \
                       [f"{row[c]:.5f}" for c in feat_cols]
                fo.write(",".join(str(v) for v in vals) + "\n")
                nrows += 1
    print(f"bvp={a.bvp} band={a.band} -> {dst}: {nrows} windows", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""M1 - neural reference BVP + region RGB traces for every manifest clip.

One pass per clip through face_geom.process_frame (the exact per-frame code the
live backend runs), then PhysNet on each 10 s window of the same 10 s / 5 s-hop
grid the features use, so training sees what serving sees: a neural BVP
computed from one 10 s window of whole-face crops.

Output fakes_out/region_bvp_cache/<generator>_<subject>.npz:
  fps, t, starts (n_win,), ref (n_win, wlen), fh/lc/rc (T,3) skin-mean RGB

Usage (server, genvenv): python extract_neural_bvp.py [--force]
"""
import argparse, json, os, sys, time
import numpy as np
import cv2

W = "/mnt/nas500/anastasia_danu_pulse"
sys.path.insert(0, W)
from face_geom import process_frame, fill_faces
from features_core import REGIONS
from neural_rppg import infer

CACHE = f"{W}/fakes_out/region_bvp_cache"
WIN, HOP = 10.0, 5.0


def extract(path):
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    faces, rgb, box = [], {r: [] for r in REGIONS}, None
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        box, face72, means = process_frame(fr, box)
        faces.append(face72)
        for r in REGIONS:
            rgb[r].append(means[r])
    cap.release()
    T = len(faces)
    faces = fill_faces(faces)
    wlen, hlen = int(WIN * fps), int(HOP * fps)
    starts = list(range(0, max(1, T - wlen + 1), hlen))
    ref = np.stack([infer(faces[s:s + wlen]) for s in starts]) if T >= wlen else np.zeros((0, wlen))
    out = {"fps": float(fps), "t": T, "starts": np.array(starts, np.int32), "ref": ref}
    for r in REGIONS:
        out[r] = np.asarray(rgb[r], np.float64)
    return out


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
            print(f"[{i+1}/{len(man)}] skip {key}", flush=True)
            continue
        t0 = time.time()
        try:
            res = extract(m["path"])
            np.savez_compressed(dst, **res)
            print(f"[{i+1}/{len(man)}] {key}: {res['t']} fr, {len(res['starts'])} win, "
                  f"{time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print(f"[{i+1}/{len(man)}] {key} ERROR {e}", flush=True)
    print("DONE neural extraction ->", CACHE, flush=True)


if __name__ == "__main__":
    main()

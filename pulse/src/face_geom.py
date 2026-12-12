#!/usr/bin/env python3
"""Per-frame face geometry shared by training (extract_neural_bvp.py) and the
live backend (server/app.py).

For one BGR frame: Haar face box with the same smoothing as extract_regions,
then
  * the whole-face crop (square, box x1.5: rPPG-Toolbox framing), RGB 72x72,
    for PhysNet;
  * skin-masked mean RGB of the three training ROIs (forehead, cheeks) for POS.
"""
import numpy as np
import cv2

from extract_regions import detect_box, ROIS, skin_mean

FACE_COEF = 1.5
FACE_SIZE = 72


def face_square(box, shape, coef=FACE_COEF):
    H, W = shape[:2]
    x, y, w, h = box
    cx, cy, s = x + w / 2.0, y + h / 2.0, max(w, h) * coef
    x0, y0 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    x1, y1 = int(min(W, cx + s / 2)), int(min(H, cy + s / 2))
    return x0, y0, x1, y1


def process_frame(bgr, prev_box):
    """-> (box, face_rgb72 or None, {region: (R,G,B) or nan-triple})."""
    box = detect_box(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), prev_box)
    if box is None:
        return None, None, {r: np.array([np.nan] * 3) for r in ROIS}
    x0, y0, x1, y1 = face_square(box, bgr.shape)
    face = bgr[y0:y1, x0:x1]
    face72 = None
    if face.size:
        face72 = cv2.cvtColor(cv2.resize(face, (FACE_SIZE, FACE_SIZE),
                                         interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    x, y, w, h = box
    means = {}
    for r, (fx0, fx1, fy0, fy1) in ROIS.items():
        a0, a1 = max(0, int(x + fx0 * w)), int(x + fx1 * w)
        b0, b1 = max(0, int(y + fy0 * h)), int(y + fy1 * h)
        m, _ = skin_mean(bgr[b0:b1, a0:a1])
        means[r] = m
    return box, face72, means


def fill_faces(faces):
    """Replace missing face crops with the nearest previous one (or zeros) so
    frame indices stay aligned with the RGB traces."""
    out, last = [], None
    first = next((f for f in faces if f is not None), None)
    for f in faces:
        if f is None:
            f = last if last is not None else (first if first is not None
                                               else np.zeros((FACE_SIZE, FACE_SIZE, 3), np.uint8))
        out.append(f)
        last = f
    return out

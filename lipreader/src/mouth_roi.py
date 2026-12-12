"""Thin-slice stage 1: video -> mouth ROI sequence.

Reads a video, detects the face per frame with MediaPipe FaceMesh, crops a
square region around the lips, and emits a (T, H, W) grayscale array plus an
optional preview video so a human can eyeball the crop quality.

This is deliberately a spike: the crop is a plain lip-bbox crop, NOT the
mean-face similarity alignment that Auto-AVSR's pretrained weights were
trained on. It proves the pipeline end to end; alignment is a later refinement
(and the main lever on word-error-rate once the VSR model is wired in).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

# Unique landmark indices that trace the lips in MediaPipe FaceMesh.
_LIP_IDS = sorted({i for pair in mp.solutions.face_mesh.FACEMESH_LIPS for i in pair})


def _lip_bbox(landmarks, w: int, h: int, margin: float) -> tuple[int, int, int, int]:
    xs = np.array([landmarks[i].x for i in _LIP_IDS]) * w
    ys = np.array([landmarks[i].y for i in _LIP_IDS]) * h
    cx, cy = xs.mean(), ys.mean()
    # Square side from the wider of the two spans, padded by `margin`.
    side = max(xs.max() - xs.min(), ys.max() - ys.min()) * (1.0 + margin)
    half = side / 2.0
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    x1, y1 = int(round(cx + half)), int(round(cy + half))
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def extract_mouth_sequence(
    video_path: str | Path,
    out_size: int = 96,
    margin: float = 0.6,
    preview_path: str | Path | None = None,
) -> tuple[np.ndarray, dict]:
    """Return (frames (T, out_size, out_size) uint8 grayscale, meta dict)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    writer = None
    crops: list[np.ndarray] = []
    detected = 0
    total = 0

    mesh = mp.solutions.face_mesh.FaceMesh(
        static_image_mode=False,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            total += 1
            h, w = frame.shape[:2]
            result = mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if not result.multi_face_landmarks:
                continue
            detected += 1
            lms = result.multi_face_landmarks[0].landmark
            x0, y0, x1, y1 = _lip_bbox(lms, w, h, margin)
            if x1 <= x0 or y1 <= y0:
                continue
            crop = frame[y0:y1, x0:x1]
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(gray, (out_size, out_size), interpolation=cv2.INTER_AREA)
            crops.append(gray)

            if preview_path is not None:
                if writer is None:
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    fps = src_fps if src_fps > 0 else 25.0
                    writer = cv2.VideoWriter(
                        str(preview_path), fourcc, fps, (out_size, out_size), isColor=False
                    )
                writer.write(gray)
    finally:
        cap.release()
        mesh.close()
        if writer is not None:
            writer.release()

    frames = np.stack(crops) if crops else np.empty((0, out_size, out_size), np.uint8)
    meta = {
        "src_fps": round(src_fps, 2),
        "total_frames": total,
        "face_detected_frames": detected,
        "kept_crops": len(crops),
        "out_size": out_size,
    }
    return frames, meta


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract mouth ROI sequence from a video.")
    ap.add_argument("video", help="path to input video (mp4/avi/webm)")
    ap.add_argument("--out", default=None, help="save ROI sequence as .npy")
    ap.add_argument("--preview", default=None, help="save a grayscale preview .mp4")
    ap.add_argument("--size", type=int, default=96)
    ap.add_argument("--margin", type=float, default=0.6)
    args = ap.parse_args()

    frames, meta = extract_mouth_sequence(
        args.video, out_size=args.size, margin=args.margin, preview_path=args.preview
    )
    print("meta:", meta)
    print("sequence shape:", frames.shape)
    if args.out and frames.size:
        np.save(args.out, frames)
        print("saved sequence ->", args.out)
    if args.preview and meta["kept_crops"]:
        print("saved preview ->", args.preview)


if __name__ == "__main__":
    main()

"""Record a short front-facing webcam clip for testing the lipreader pipeline.

Usage:
    python src/record_clip.py data/clip1.mp4 --seconds 4 --phrase "the quick brown fox"

Press 'q' to stop early. The spoken phrase is printed so you can keep a
ground-truth transcript next to the file for a later word-error-rate check.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def record(out_path: str, seconds: float, phrase: str | None, cam: int) -> None:
    cap = cv2.VideoCapture(cam)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open webcam index {cam}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    if phrase:
        print(f'Say: "{phrase}"')
    print(f"Recording {seconds}s at ~{fps:.0f} fps ... (press q to stop)")
    start = time.time()
    try:
        while time.time() - start < seconds:
            ok, frame = cap.read()
            if not ok:
                break
            writer.write(frame)
            cv2.imshow("recording (q to stop)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        writer.release()
        cv2.destroyAllWindows()
    print("saved ->", out_path)
    if phrase:
        Path(out_path).with_suffix(".txt").write_text(phrase, encoding="utf-8")
        print("ground-truth transcript ->", Path(out_path).with_suffix(".txt"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", help="output mp4 path")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--phrase", default=None, help="phrase you will speak (saved as ground truth)")
    ap.add_argument("--cam", type=int, default=0)
    args = ap.parse_args()
    record(args.out, args.seconds, args.phrase, args.cam)


if __name__ == "__main__":
    main()

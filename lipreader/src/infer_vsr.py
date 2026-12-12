"""Thin-slice entry point: video file -> lip-read transcript.

Adapts Auto-AVSR's `tutorials/inference.ipynb` InferencePipeline to:
  - use the MediaPipe detector (the challenge's named tool, no CUDA, few deps)
  - run on CPU (this laptop has no CUDA GPU)
  - report wall-clock latency (our first subtitle-delay data point)

Pipeline: read video -> MediaPipe face keypoints -> affine mean-face mouth
crop (reused from the repo, matches the pretrained weights' preprocessing) ->
VSR conformer + beam search -> text.

Usage:
    python src/infer_vsr.py data/clip.mp4 \
        --weights models/vsr_trlrs2lrs3vox2avsp_base.pth
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from argparse import Namespace
from pathlib import Path

# Make the cloned Auto-AVSR package importable (its modules use top-level
# imports like `from lightning import ...`, relative to the repo root).
_REPO_ROOT = (Path(__file__).resolve().parent.parent / "auto_avsr").resolve()
if not _REPO_ROOT.is_dir():
    raise SystemExit(f"auto_avsr repo not found at {_REPO_ROOT}")
sys.path.insert(0, str(_REPO_ROOT))

import torch  # noqa: E402
import torchvision  # noqa: E402

from lightning import ModelModule  # noqa: E402  (resolves to auto_avsr/lightning.py)
from datamodule.transforms import VideoTransform  # noqa: E402


class VSRInference(torch.nn.Module):
    """Video-only speech recognition on CPU with the MediaPipe front end."""

    def __init__(self, weights_path: str):
        super().__init__()
        from preparation.detectors.mediapipe.detector import LandmarksDetector
        from preparation.detectors.mediapipe.video_process import VideoProcess

        self.landmarks_detector = LandmarksDetector()
        self.video_process = VideoProcess(convert_gray=False)
        self.video_transform = VideoTransform(subset="test")

        args = Namespace(modality="video")
        self.modelmodule = ModelModule(args)
        ckpt = torch.load(weights_path, map_location="cpu")
        self.modelmodule.model.load_state_dict(ckpt)
        self.modelmodule.eval()

    @staticmethod
    def _read_video(path: str, target_fps: float = 25.0):
        # (T, H, W, C) uint8 RGB, resampled to target_fps (models trained @25fps)
        import cv2
        import numpy as np

        cap = cv2.VideoCapture(path)
        if not cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        src_fps = cap.get(cv2.CAP_PROP_FPS) or target_fps
        frames = []
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        cap.release()
        video = np.asarray(frames)
        if abs(src_fps - target_fps) > 0.1 and len(video) > 1:
            duration = len(video) / src_fps
            n_out = max(1, int(round(duration * target_fps)))
            idx = np.linspace(0, len(video) - 1, n_out).round().astype(int)
            video = video[idx]
        return video, src_fps

    def forward(self, video_path: str) -> str:
        video, src_fps = self._read_video(os.path.abspath(video_path))
        self.last_src_fps = src_fps
        self.last_num_frames = len(video)
        landmarks = self.landmarks_detector(video)
        patches = self.video_process(video, landmarks)  # (T, 96, 96, 3)
        tensor = torch.tensor(patches).permute(0, 3, 1, 2)  # (T, C, H, W)
        tensor = self.video_transform(tensor)
        with torch.no_grad():
            return self.modelmodule(tensor)


def main() -> None:
    ap = argparse.ArgumentParser(description="Lip-read a video file (VSR).")
    ap.add_argument("video", help="path to a front-facing face video")
    ap.add_argument(
        "--weights",
        default="models/vsr_trlrs2lrs3vox2avsp_base.pth",
        help="path to the VSR checkpoint (.pth)",
    )
    ap.add_argument("--threads", type=int, default=0, help="torch CPU threads (0 = default)")
    args = ap.parse_args()

    if args.threads > 0:
        torch.set_num_threads(args.threads)

    if not Path(args.weights).is_file():
        raise SystemExit(f"checkpoint not found: {args.weights}")
    if not Path(args.video).is_file():
        raise SystemExit(f"video not found: {args.video}")

    t0 = time.time()
    pipeline = VSRInference(args.weights)
    t_load = time.time() - t0

    t1 = time.time()
    transcript = pipeline(args.video)
    t_infer = time.time() - t1

    n = getattr(pipeline, "last_num_frames", 0)
    src_fps = getattr(pipeline, "last_src_fps", 0.0)
    clip_secs = n / 25.0 if n else 0.0
    rtf = (t_infer / clip_secs) if clip_secs else float("nan")
    print("-" * 60)
    print("TRANSCRIPT:", transcript)
    print("-" * 60)
    print(f"source fps: {src_fps:.1f} -> 25.0   frames@25: {n}   clip: {clip_secs:.1f}s")
    print(f"model load: {t_load:.1f}s   inference: {t_infer:.1f}s   (CPU)")
    print(f"real-time factor: {rtf:.1f}x  (<1 = faster than real time)")


if __name__ == "__main__":
    main()

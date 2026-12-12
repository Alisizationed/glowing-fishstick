#!/usr/bin/env python3
"""Neural rPPG front-end: PhysNet (rPPG-Toolbox) with the PURE-pretrained
DiffNormalized checkpoint.

PURE, not UBFC: our deepfake benchmark is built from UBFC subjects, so a
UBFC-trained model would have seen these faces and inflate the results.

Input contract (matches the toolbox's PURE_PhysNet config): RGB frames at
~30 fps, resized to 72x72, DiffNormalized, processed in 128-frame chunks.
The model predicts the *derivative* of the BVP, so the output is integrated
(cumsum) and detrended before use, as the toolbox does.

    from neural_rppg import infer
    bvp = infer(list_of_rgb_uint8_crops)   # -> np.ndarray, len == len(crops)
"""
import sys
import numpy as np

W = "/mnt/nas500/anastasia_danu_pulse"
TOOLBOX = f"{W}/gen/rPPG-Toolbox"
CKPT = f"{TOOLBOX}/final_model_release/PURE_PhysNet_DiffNormalized.pth"
CHUNK = 128
SIZE = 72
MODEL_NAME = "PhysNet (PURE)"

_model = None
_device = None


def _load(device=None):
    global _model, _device
    if _model is not None:
        return _model, _device
    import torch
    if TOOLBOX not in sys.path:
        sys.path.insert(0, TOOLBOX)
    from neural_methods.model.PhysNet import PhysNet_padding_Encoder_Decoder_MAX
    _device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    m = PhysNet_padding_Encoder_Decoder_MAX(frames=CHUNK)
    sd = torch.load(CKPT, map_location=_device, weights_only=False)
    if isinstance(sd, dict) and "state_dict" in sd:
        sd = sd["state_dict"]
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    m.load_state_dict(sd)
    m.to(_device).eval()
    _model = m
    return _model, _device


def _resize_stack(crops):
    import cv2
    return np.stack([cv2.resize(c, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
                     for c in crops]).astype(np.float32)


def diff_normalize(frames):
    """rPPG-Toolbox BaseLoader.diff_normalize_data, vectorised."""
    d = (frames[1:] - frames[:-1]) / (frames[1:] + frames[:-1] + 1e-7)
    d = d / (np.std(d) + 1e-9)
    d = np.concatenate([d, np.zeros_like(frames[:1])], axis=0)
    d[~np.isfinite(d)] = 0
    return d.astype(np.float32)


def infer(crops, device=None):
    """RGB uint8 crops (T, h, w, 3) at ~30 fps -> integrated BVP of length T."""
    import torch
    from scipy.signal import detrend
    T = len(crops)
    if T < 16:
        return np.zeros(T)
    x = diff_normalize(_resize_stack(crops))
    m, dev = _load(device)
    starts = list(range(0, max(1, T - CHUNK + 1), CHUNK))
    if T > CHUNK and starts[-1] + CHUNK < T:
        starts.append(T - CHUNK)            # last chunk aligned to the end
    out, cnt = np.zeros(T), np.zeros(T)
    with torch.no_grad():
        for s in starts:
            seg = x[s:s + CHUNK]
            n = len(seg)
            if n < CHUNK:
                seg = np.pad(seg, ((0, CHUNK - n), (0, 0), (0, 0), (0, 0)))
            t = torch.from_numpy(seg).permute(3, 0, 1, 2)[None].to(dev)   # N,C,D,H,W
            y = m(t)[0].reshape(-1).float().cpu().numpy()[:n]
            out[s:s + n] += y
            cnt[s:s + n] += 1
    deriv = out / np.maximum(cnt, 1)
    return detrend(np.cumsum(deriv))

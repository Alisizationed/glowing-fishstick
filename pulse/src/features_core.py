#!/usr/bin/env python3
"""Shared pulse-coherence feature math.

Imported by the offline pipeline (coherence_features.py) AND the live backend
(server/app.py), so serving computes exactly the features the classifier was
trained on. Change the math here only, never in a copy.

Two feature families per 10 s window:
  region coherence (POS, original Phase-2 set):
      corr_fh_lc, corr_fh_rc, corr_lc_rc, mean_corr, hr_std, snr_mean, snr_min, hr_fh
  neural reference (PhysNet whole-face BVP as a clean reference):
      corr_fh_ref, corr_lc_ref, corr_rc_ref, mean_ref_corr, snr_ref, hr_ref
"""
import numpy as np
from scipy.signal import butter, filtfilt

REGIONS = ["fh", "lc", "rc"]
BANDS = {"cardiac": (0.7, 3.0), "control": (3.5, 6.0)}
PAIRS = [("fh", "lc"), ("fh", "rc"), ("lc", "rc")]

POS_FEATS = ["corr_fh_lc", "corr_fh_rc", "corr_lc_rc", "mean_corr",
             "hr_std", "snr_mean", "snr_min"]
REF_FEATS = ["corr_fh_ref", "corr_lc_ref", "corr_rc_ref", "mean_ref_corr", "snr_ref"]
NEURAL_FEATS = POS_FEATS + REF_FEATS


def interp_nan(x):
    x = np.array(x, dtype=np.float64, copy=True)
    for c in range(x.shape[1]):
        col = x[:, c]
        bad = ~np.isfinite(col)
        if bad.all():
            return None
        if bad.any():
            idx = np.arange(len(col))
            col[bad] = np.interp(idx[bad], idx[~bad], col[~bad])
    return x


def pos_bvp(rgb, fps):
    """POS (Wang 2017) overlap-add over 1.6 s sub-windows."""
    N = len(rgb)
    l = max(8, int(1.6 * fps))
    H = np.zeros(N)
    P = np.array([[0, 1, -1], [-2, 1, 1]], float)
    for n in range(0, N - l + 1):
        C = rgb[n:n + l].T
        mu = C.mean(axis=1, keepdims=True) + 1e-9
        S = P @ (C / mu)
        s1, s2 = S[0], S[1]
        h = s1 + (s1.std() / (s2.std() + 1e-9)) * s2
        H[n:n + l] += (h - h.mean())
    return H


def bandpassed(sig, fps, lo, hi):
    ny = fps / 2.0
    hi = min(hi, ny - 0.05)
    b, a = butter(3, [lo / ny, hi / ny], btype="band")
    return filtfilt(b, a, sig)


def hr_snr(sig, fps, lo, hi):
    n = len(sig)
    f = np.fft.rfftfreq(n, 1.0 / fps)
    P = np.abs(np.fft.rfft(sig * np.hanning(n))) ** 2
    band = (f >= lo) & (f <= hi)
    if not band.any() or P[band].sum() <= 0:
        return np.nan, 0.0
    fb, Pb = f[band], P[band]
    pk = fb[np.argmax(Pb)]
    sig_mask = (fb >= pk - 0.2) & (fb <= pk + 0.2)
    snr = Pb[sig_mask].sum() / (Pb.sum() - Pb[sig_mask].sum() + 1e-9)
    return pk * 60.0, float(snr)


def region_bvps(rgb_by_region, fps, lo, hi, wlen=None):
    """{region: (T,3) RGB} -> {region: band-passed POS BVP}, or None if unusable."""
    seg = {}
    for r in REGIONS:
        rgb = np.asarray(rgb_by_region[r], dtype=np.float64)
        if wlen is not None and len(rgb) < wlen * 0.9:
            return None
        if np.mean(~np.isfinite(rgb[:, 0])) > 0.3:
            return None
        rgb = interp_nan(rgb)
        if rgb is None:
            return None
        seg[r] = bandpassed(pos_bvp(rgb, fps), fps, lo, hi)
    return seg


def _corr(a, b):
    c = np.corrcoef(a, b)[0, 1]
    return float(c) if np.isfinite(c) else 0.0


def window_features(rgb_by_region, fps, lo, hi, ref_bvp=None, wlen=None):
    """All features for one window. ref_bvp = raw (un-band-passed) neural BVP
    for the same frames, or None for the POS-only set. Returns (row, seg, ref)
    with seg/ref the band-passed traces (for the UI), or (None, None, None)."""
    seg = region_bvps(rgb_by_region, fps, lo, hi, wlen)
    if seg is None:
        return None, None, None
    row = {f"corr_{i}_{j}": _corr(seg[i], seg[j]) for i, j in PAIRS}
    hrs, snrs = {}, []
    for r in REGIONS:
        hr, snr = hr_snr(seg[r], fps, lo, hi)
        hrs[r] = hr
        snrs.append(snr)
    row["mean_corr"] = float(np.nanmean([row[f"corr_{i}_{j}"] for i, j in PAIRS]))
    row["hr_std"] = float(np.nanstd([hrs[r] for r in REGIONS]))
    row["snr_mean"] = float(np.nanmean(snrs))
    row["snr_min"] = float(np.nanmin(snrs))
    row["hr_fh"] = float(hrs["fh"])
    row["_hr"] = {r: float(hrs[r]) for r in REGIONS}
    ref = None
    if ref_bvp is not None:
        ref = bandpassed(np.asarray(ref_bvp, dtype=np.float64), fps, lo, hi)
        n = min(len(ref), *(len(seg[r]) for r in REGIONS))
        for r in REGIONS:
            row[f"corr_{r}_ref"] = _corr(seg[r][:n], ref[:n])
        row["mean_ref_corr"] = float(np.mean([row[f"corr_{r}_ref"] for r in REGIONS]))
        hr_ref, snr_ref = hr_snr(ref, fps, lo, hi)
        row["snr_ref"] = float(snr_ref)
        row["hr_ref"] = float(hr_ref)
    return row, seg, ref

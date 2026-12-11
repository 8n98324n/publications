# Copyright (c) 2026 Ivan Liu.
# Licensed under CC BY 4.0.
"""Shared paths, constants, and cluster-aware statistical helpers for Studies 2-3 & Supp. S3.

Every script in ``study2_3_extensions/`` imports from this module so that random seeds,
canonical speaker-ID normalization, cluster-disjoint cross-validation, paired cluster
bootstrap inference, and calibration metrics are identical across Study 2, Study 3, and
Supplementary Section S3. The functions mirror the coding conventions of
``../statistical_analysis/common.py`` and implement Sections 2.2-2.3, 3.2-3.3, and
Supplementary Tables S1-S3 of the manuscript.
"""
from __future__ import annotations

import os
import re
import subprocess
from typing import Callable

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import binomtest

# --------------------------------------------------------------------------- paths
HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "outputs")
os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

# --------------------------------------------------------------------------- constants
SEED = 42
NB = 10_000           # paired cluster-bootstrap resamples (Phipson-Smyth min p = .0002)
N_FOLDS = 5           # cluster-disjoint GroupKFold splits
MAX_FRAMES = 16       # uniformly sampled RGB frames per clip
TARGET_FPS = 1.0      # video sampling rate (fps)
MAX_SIDE = 384        # maximum spatial dimension for video frames
AUDIO_SR = 16_000     # mono audio sampling rate (Hz)
MAX_AUDIO_SEC = 45    # upper cap on clip audio duration (s)

SYSTEM_PROMPT = (
    "You are Qwen, a virtual human developed by the Qwen Team, Alibaba Group, "
    "capable of perceiving auditory and visual inputs, as well as generating text and speech."
)


# --------------------------------------------------------------------------- ID & media helpers
def canonicalize_mu3d_speaker_id(speaker_id: str) -> str:
    """Section 2.3 / Supp. S3: normalize MU3D filename zero-padding variants to 80 canonical speakers.

    Official MU3D filenames contain two zero-padding variants (``WM13``/``WM013`` and
    ``WM19``/``WM019``). Normalizing numeric suffixes to three digits yields exactly
    80 unique speakers with 4 clips each, guaranteeing zero speaker leakage across folds.
    """
    return re.sub(r"^([A-Z]+)(\d+)$", lambda m: f"{m.group(1)}{int(m.group(2)):03d}", str(speaker_id).strip())


def extract_mono_wav(video_path: str, cache_dir: str, key: str) -> str:
    """Extract a 16 kHz mono WAV track from ``video_path`` into ``cache_dir`` via ffmpeg."""
    os.makedirs(cache_dir, exist_ok=True)
    wav_path = os.path.join(cache_dir, f"{key}.wav")
    if not os.path.exists(wav_path):
        subprocess.check_call(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", video_path,
             "-vn", "-ac", "1", "-ar", str(AUDIO_SR), wav_path]
        )
    return wav_path


def load_video_frames(
    video_path: str,
    max_frames: int = MAX_FRAMES,
    target_fps: float = TARGET_FPS,
    max_side: int = MAX_SIDE,
) -> list[Image.Image]:
    """Decode uniformly sampled RGB PIL frames from ``video_path`` using OpenCV."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if fps <= 0 or np.isnan(fps):
        fps = 30.0
    step = max(1, int(round(fps / target_fps)))
    frames: list[Image.Image] = []
    idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if idx % step == 0:
            img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            w, h = img.size
            scale = min(1.0, max_side / max(w, h))
            if scale < 1.0:
                img = img.resize((int(w * scale), int(h * scale)))
            frames.append(img)
        idx += 1
    cap.release()
    if len(frames) > max_frames:
        idxs = np.linspace(0, len(frames) - 1, max_frames, dtype=int)
        frames = [frames[k] for k in idxs]
    return frames


# --------------------------------------------------------------------------- calibration & inference (Section 2.2 / Supp. S3)
def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Section 2.2 / Supp. S3: 10-bin Expected Calibration Error (ECE) on predicted probabilities in [0, 1]."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        mask = (y_prob >= lo) & (y_prob <= hi if i == n_bins - 1 else y_prob < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(y_prob[mask])))
    return float(ece)


def mcnemar_exact(ok_new: np.ndarray, ok_base: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired binary correctness indicators.

    Returns ``(n_improved, n_worsened, p_two_sided)``.
    """
    ok_new = np.asarray(ok_new, dtype=int)
    ok_base = np.asarray(ok_base, dtype=int)
    b = int(np.sum((ok_new == 1) & (ok_base == 0)))
    c = int(np.sum((ok_new == 0) & (ok_base == 1)))
    if b + c == 0:
        return b, c, 1.0
    p = float(binomtest(min(b, c), b + c, 0.5, alternative="two-sided").pvalue)
    return b, c, round(p, 5)


def paired_cluster_bootstrap(
    y: np.ndarray,
    new_vals: np.ndarray,
    base_vals: np.ndarray,
    clusters: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_boot: int = NB,
    seed: int = SEED,
) -> dict[str, float | int]:
    """Section 2.2 / Supp. S3: paired cluster-level bootstrap for head-versus-zero-shot differences.

    Resamples independent cluster units (courtroom trials, canonical speakers, or source
    videos) with replacement ``n_boot`` times. Reports exact point-estimate differences
    ``delta = metric(new) - metric(base)``, percentile 95% CIs, and Phipson-Smyth (2010)
    exact two-sided empirical p-values with floor ``2 / (B + 1)``.
    """
    pt_new = float(metric_fn(y, new_vals))
    pt_base = float(metric_fn(y, base_vals))
    pt_delta = pt_new - pt_base

    rng = np.random.default_rng(seed)
    uniq = np.unique(clusters)
    idx_map = {g: np.where(clusters == g)[0] for g in uniq}
    diffs = []
    for _ in range(n_boot):
        samp = np.concatenate([idx_map[g] for g in rng.choice(uniq, len(uniq), replace=True)])
        try:
            v1 = metric_fn(y[samp], new_vals[samp])
            v0 = metric_fn(y[samp], base_vals[samp])
            if np.isfinite(v1) and np.isfinite(v0):
                diffs.append(v1 - v0)
        except Exception:
            continue
    arr = np.asarray(diffs, dtype=float)
    b_eff = len(arr)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    p_lo = (int(np.sum(arr <= 0)) + 1) / (b_eff + 1)
    p_hi = (int(np.sum(arr >= 0)) + 1) / (b_eff + 1)
    p_two = min(1.0, 2.0 * min(p_lo, p_hi))
    return {
        "new": round(pt_new, 4),
        "base": round(pt_base, 4),
        "delta": round(pt_delta, 4),
        "ci_lo": round(float(lo), 4),
        "ci_hi": round(float(hi), 4),
        "p_two": round(float(p_two), 5),
        "n_boot": b_eff,
    }


def load_summary_table(filename: str) -> pd.DataFrame:
    """Load a frozen summary CSV from ``study2_3_extensions/data/``."""
    path = os.path.join(DATA_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Expected committed summary file not found: {path}")
    return pd.read_csv(path)

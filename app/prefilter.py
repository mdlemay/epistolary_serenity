"""Fast multi-core CPU photo prefiltering (burst deduplication + blur/exposure filtering)."""

from __future__ import annotations

import logging
import os
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image
from scipy.ndimage import laplace

from app.models import OllamaSettings, PhotoItem
from app.scanner import load_oriented_image

logger = logging.getLogger(__name__)


@dataclass
class _PhotoSignature:
    """Compact visual signature for fast multi-signal burst deduplication and quality scoring."""

    quality: float
    sharp_var: float
    mean_lum: float
    dhash: int
    thumb_vec: np.ndarray  # normalized 16x16x3 float32 vector
    color_hist: np.ndarray  # normalized 4x4x4 = 64-bin RGB histogram


def _compute_dhash(gray_9x8: np.ndarray) -> int:
    """Compute a 64-bit difference hash from a 9x8 grayscale array."""
    diff = gray_9x8[:, 1:] > gray_9x8[:, :-1]
    bits = 0
    for val in diff.flatten():
        bits = (bits << 1) | int(bool(val))
    return bits


def _hamming_distance(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))


def _compute_signature(path: Path) -> _PhotoSignature:
    """Compute sharpness/exposure quality, dHash, 16x16 color layout, and 64-bin RGB histogram."""
    try:
        img = load_oriented_image(path, max_size=(320, 320))
        gray_img = img.convert("L")
        arr = np.asarray(gray_img, dtype=np.float32)

        # Sharpness via Laplacian variance
        lap = laplace(arr)
        sharp_var = float(np.var(lap))
        sharp_score = min(1.0, sharp_var / 350.0)

        # Exposure quality
        mean_lum = float(np.mean(arr))
        if mean_lum < 35.0:
            exp_score = max(0.0, mean_lum / 35.0)
        elif mean_lum > 225.0:
            exp_score = max(0.0, (255.0 - mean_lum) / 30.0)
        else:
            exp_score = 1.0

        # Contrast quality
        std_lum = float(np.std(arr))
        contrast_score = min(1.0, std_lum / 55.0)

        quality = max(0.0, min(100.0, 100.0 * (0.50 * sharp_score + 0.30 * exp_score + 0.20 * contrast_score)))

        # 1. 64-bit dHash
        small_gray = np.asarray(gray_img.resize((9, 8), Image.Resampling.BILINEAR), dtype=np.float32)
        dhash = _compute_dhash(small_gray)

        # 2. Normalized 16x16 RGB color-layout vector (robust to small jitter/head movement)
        thumb16 = np.asarray(img.resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32).reshape(-1)
        t_norm = float(np.linalg.norm(thumb16))
        thumb_vec = thumb16 / t_norm if t_norm > 1e-6 else np.zeros_like(thumb16)

        # 3. Normalized 4x4x4 (64-bin) RGB histogram (invariant to slight camera pan/tilt)
        rgb64 = np.asarray(img.resize((64, 64), Image.Resampling.BILINEAR), dtype=np.uint8)
        bins = (
            (rgb64[:, :, 0].astype(np.int32) >> 6) * 16
            + (rgb64[:, :, 1].astype(np.int32) >> 6) * 4
            + (rgb64[:, :, 2].astype(np.int32) >> 6)
        )
        hist = np.bincount(bins.reshape(-1), minlength=64).astype(np.float32)
        h_norm = float(np.linalg.norm(hist))
        color_hist = hist / h_norm if h_norm > 1e-6 else hist

        return _PhotoSignature(
            quality=quality,
            sharp_var=sharp_var,
            mean_lum=mean_lum,
            dhash=dhash,
            thumb_vec=thumb_vec,
            color_hist=color_hist,
        )
    except Exception as exc:
        logger.debug("Local prefilter failed on %s: %s", path, exc)
        return _PhotoSignature(
            quality=50.0,
            sharp_var=100.0,
            mean_lum=128.0,
            dhash=0,
            thumb_vec=np.zeros(16 * 16 * 3, dtype=np.float32),
            color_hist=np.zeros(64, dtype=np.float32),
        )


def compute_local_quality_and_hash(path: Path) -> tuple[float, int]:
    """Compute a fast [0, 100] sharpness/exposure quality score and 64-bit perceptual dHash."""
    sig = _compute_signature(path)
    return sig.quality, sig.dhash


def _is_burst_duplicate(dt_sec: float, sig_a: _PhotoSignature, sig_b: _PhotoSignature) -> bool:
    """Time-adaptive multi-signal burst/retake similarity check."""
    d_dist = _hamming_distance(sig_a.dhash, sig_b.dhash)
    t_sim = _cosine_sim(sig_a.thumb_vec, sig_b.thumb_vec)
    h_sim = _cosine_sim(sig_a.color_hist, sig_b.color_hist)

    # Rapid handheld burst (<= 15 seconds apart): tolerates camera shake, slight pan, & movement
    if dt_sec <= 15.0:
        if d_dist <= 18 or t_sim >= 0.90:
            return True
        if h_sim >= 0.88 and (d_dist <= 24 or t_sim >= 0.84):
            return True
        return False

    # Same-pose retake (15 seconds to 5 minutes apart)
    if dt_sec <= 300.0:
        if d_dist <= 14:
            return True
        if t_sim >= 0.94 and h_sim >= 0.90:
            return True
        return False

    # Same-scene duplicate (5 to 20 minutes apart)
    if dt_sec <= 1200.0:
        return d_dist <= 10 and t_sim >= 0.95 and h_sim >= 0.92

    return False


def _is_unusable_frame(sig: _PhotoSignature) -> bool:
    """Detect pitch-black pocket shots, completely blown-out frames, or extreme motion blur."""
    if sig.mean_lum < 16.0 or sig.mean_lum > 246.0:
        return True
    if sig.sharp_var < 15.0 and sig.quality < 22.0:
        return True
    return False


def local_prefilter_photos(
    photos: list[PhotoItem],
    max_candidates: int = 0,
    burst_window_sec: float = 1200.0,
    executor: Optional[ThreadPoolExecutor] = None,
) -> list[PhotoItem]:
    """Collapse handheld photo bursts (keeping the sharpest frame) and drop unusable shots.

    If ``max_candidates <= 0``, returns all surviving photos.
    """
    if not photos:
        return []
    ordered = sorted(photos, key=lambda p: p.taken_at)

    # Pillow, NumPy, and SciPy release the GIL, so ThreadPoolExecutor scales across all CPU cores
    if len(ordered) <= 1:
        sigs = [_compute_signature(p.path) for p in ordered]
    elif executor is not None:
        sigs = list(executor.map(lambda p: _compute_signature(p.path), ordered))
    else:
        max_workers = max(1, os.cpu_count() or 4)
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            sigs = list(pool.map(lambda p: _compute_signature(p.path), ordered))

    # Each burst group tracks [best_photo, best_sig, last_sig, last_taken_at]
    # Comparing against both best_sig and last_sig catches chained handheld pans/bursts!
    groups: list[list] = []
    for photo, sig in zip(ordered, sigs):
        merged = False
        for idx in range(len(groups) - 1, -1, -1):
            best_p, best_sig, last_sig, last_dt = groups[idx]
            dt_sec = (photo.taken_at - last_dt).total_seconds()
            if dt_sec > burst_window_sec:
                break
            if _is_burst_duplicate(dt_sec, sig, last_sig) or _is_burst_duplicate(
                (photo.taken_at - best_p.taken_at).total_seconds(), sig, best_sig
            ):
                if sig.quality > best_sig.quality:
                    groups[idx][0] = photo
                    groups[idx][1] = sig
                groups[idx][2] = sig
                groups[idx][3] = photo.taken_at
                merged = True
                break
        if not merged:
            groups.append([photo, sig, sig, photo.taken_at])

    # Drop unusable black/blown-out/severely blurry frames (always keep at least 1 photo)
    usable = [(g[0], g[1]) for g in groups if not _is_unusable_frame(g[1])]
    if not usable:
        best_group = max(groups, key=lambda g: g[1].quality)
        usable = [(best_group[0], best_group[1])]

    if max_candidates <= 0 or len(usable) <= max_candidates:
        return [p for p, _ in usable]

    top_by_quality = sorted(usable, key=lambda t: -t[1].quality)[:max_candidates]
    top_by_quality.sort(key=lambda t: t[0].taken_at)
    return [p for p, _ in top_by_quality]


def prefilter_cluster_photos(
    photos: list[PhotoItem],
    settings: OllamaSettings,
    cancel_event: Optional[threading.Event] = None,
    status_cb: Optional[Callable[[str], None]] = None,
    executor: Optional[ThreadPoolExecutor] = None,
) -> list[PhotoItem]:
    """Run local burst-dedup & quality prefiltering before sending surviving photos to Ollama."""
    if not photos:
        return []

    limit = max(0, settings.max_photos_per_cluster)
    if settings.enable_local_prefilter:
        if status_cb is not None:
            status_cb(f"Local prefilter: deduplicating bursts & checking quality ({len(photos)} photos)...")
        return local_prefilter_photos(photos, max_candidates=limit, executor=executor)

    if limit == 0 or len(photos) <= limit:
        return list(photos)
    ordered = sorted(photos, key=lambda p: p.taken_at)
    if limit == 1:
        return [ordered[len(ordered) // 2]]
    indices = sorted({round(i * (len(ordered) - 1) / (limit - 1)) for i in range(limit)})
    return [ordered[i] for i in indices]

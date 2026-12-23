"""Background-aware caption overlay placement using clutter/saliency integral images."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from PIL import Image
from scipy.ndimage import sobel, uniform_filter

from app.models import CaptionBox


def _integral_image(arr: np.ndarray) -> np.ndarray:
    """Return 2D summed-area table padded with a leading zero row and column."""
    h, w = arr.shape
    sat = np.zeros((h + 1, w + 1), dtype=np.float64)
    sat[1:, 1:] = np.cumsum(np.cumsum(arr, axis=0), axis=1)
    return sat


def _box_mean(sat: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> float:
    area = (x1 - x0) * (y1 - y0)
    if area <= 0:
        return 1.0
    total = sat[y1, x1] - sat[y0, x1] - sat[y1, x0] + sat[y0, x0]
    return float(total / area)


def _compute_clutter_and_luminance(
    image: Image.Image,
    analysis_width: int = 360,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute normalized [0, 1] clutter map and luminance map for an RGB image."""
    img = image.convert("RGB")
    w, h = img.size
    if w > analysis_width:
        scale = analysis_width / float(w)
        new_h = max(64, int(round(h * scale)))
        img = img.resize((analysis_width, new_h), Image.Resampling.BILINEAR)

    rgb = np.asarray(img, dtype=np.float32) / 255.0
    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]

    # Luminance (Rec. 601)
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    # 1. Edge magnitude via Sobel gradients
    gx = sobel(lum, axis=1)
    gy = sobel(lum, axis=0)
    edge = np.hypot(gx, gy)
    edge_scale = float(np.percentile(edge, 95))
    edge_norm = np.clip(edge / max(edge_scale, 1e-4), 0.0, 1.0)

    # 2. Local color standard deviation (texture / busy foreground detector)
    win = max(7, int(round(min(rgb.shape[0], rgb.shape[1]) * 0.05)))
    var_sum = np.zeros_like(lum)
    for ch in range(3):
        c = rgb[:, :, ch]
        mean_c = uniform_filter(c, size=win, mode="reflect")
        mean_c2 = uniform_filter(c * c, size=win, mode="reflect")
        var_sum += np.maximum(mean_c2 - mean_c * mean_c, 0.0)
    local_std = np.sqrt(var_sum / 3.0)
    std_scale = float(np.percentile(local_std, 95))
    std_norm = np.clip(local_std / max(std_scale, 1e-4), 0.0, 1.0)

    # 3. Mild center-bias penalty so perimeter background regions win ties
    ah, aw = lum.shape
    yy, xx = np.mgrid[0:ah, 0:aw]
    nx = (xx / max(aw - 1, 1)) - 0.5
    ny = (yy / max(ah - 1, 1)) - 0.48
    center_penalty = np.exp(-((nx / 0.30) ** 2 + (ny / 0.30) ** 2)).astype(np.float32)

    clutter = (
        0.42 * edge_norm
        + 0.33 * std_norm
        + 0.13 * center_penalty
    )
    return clutter, lum


def _estimate_caption_box_dims(
    caption: str,
    photo_aspect: float,
) -> tuple[float, float]:
    """Estimate relative (width, height) of the caption box based on text length and aspect."""
    length = len(caption.strip())
    if length <= 24:
        lines = 1
        chars_per_line = max(10, length)
    elif length <= 54:
        lines = 2
        chars_per_line = math.ceil(length / 2.0)
    else:
        lines = 3
        chars_per_line = min(32, math.ceil(length / 3.0))

    # Scale width/height reasonably across portrait and landscape frames
    rel_w = min(0.86, max(0.30, 0.10 + chars_per_line * 0.024 / max(0.75, min(1.35, photo_aspect))))
    base_line_h = 0.085 * min(1.30, max(0.75, photo_aspect))
    rel_h = min(0.30, max(0.11, 0.035 + lines * base_line_h))
    return rel_w, rel_h


def find_best_caption_box(
    image: Image.Image,
    caption: str,
    box_aspect_override: Optional[float] = None,
) -> Optional[CaptionBox]:
    """Find the most uniform background region on ``image`` for overlaying ``caption``."""
    text = caption.strip()
    if not text:
        return None

    clutter, lum = _compute_clutter_and_luminance(image)
    ah, aw = clutter.shape
    aspect = box_aspect_override if box_aspect_override and box_aspect_override > 0 else (aw / max(ah, 1))

    rel_w, rel_h = _estimate_caption_box_dims(text, aspect)
    box_w = max(16, min(aw - 4, int(round(rel_w * aw))))
    box_h = max(12, min(ah - 4, int(round(rel_h * ah))))

    margin_x = max(2, int(round(0.035 * aw)))
    margin_y = max(2, int(round(0.035 * ah)))

    min_x = margin_x
    max_x = max(min_x, aw - margin_x - box_w)
    min_y = margin_y
    max_y = max(min_y, ah - margin_y - box_h)

    sat_clutter = _integral_image(clutter)
    sat_lum = _integral_image(lum)

    # Generate candidate positions emphasizing edges/corners plus interior fallbacks
    xs = sorted(
        {
            min_x,
            max_x,
            (min_x + max_x) // 2,
            min_x + (max_x - min_x) // 4,
            min_x + (3 * (max_x - min_x)) // 4,
        }
    )
    ys = sorted(
        {
            min_y,
            max_y,
            min_y + (max_y - min_y) // 6,
            max_y - (max_y - min_y) // 6,
            (min_y + max_y) // 2,
        }
    )

    best_score = float("inf")
    best_rect = (min_x, max_y, min_x + box_w, max_y + box_h)

    for y0 in ys:
        y1 = min(ah, y0 + box_h)
        for x0 in xs:
            x1 = min(aw, x0 + box_w)
            score = _box_mean(sat_clutter, x0, y0, x1, y1)
            # Slight preference for bottom/top edges over dead-middle y
            rel_cy = ((y0 + y1) * 0.5) / ah
            if 0.35 < rel_cy < 0.65:
                score += 0.04
            if score < best_score:
                best_score = score
                best_rect = (x0, y0, x1, y1)

    bx0, by0, bx1, by1 = best_rect
    mean_lum = _box_mean(sat_lum, bx0, by0, bx1, by1)

    # Choose adaptive high-contrast text and subtle backing pill
    if mean_lum >= 0.62:
        text_color = (22, 24, 28)
        bg_color = (255, 255, 255)
        bg_alpha = 0.68
    else:
        text_color = (255, 255, 255)
        bg_color = (16, 18, 24)
        bg_alpha = 0.58

    rel_x = bx0 / float(aw)
    rel_y = by0 / float(ah)
    actual_rel_w = (bx1 - bx0) / float(aw)
    actual_rel_h = (by1 - by0) / float(ah)

    center_x = rel_x + actual_rel_w * 0.5
    if center_x < 0.38:
        alignment = "left"
    elif center_x > 0.62:
        alignment = "right"
    else:
        alignment = "center"

    return CaptionBox(
        rel_x=rel_x,
        rel_y=rel_y,
        rel_w=actual_rel_w,
        rel_h=actual_rel_h,
        text_color=text_color,
        bg_color=bg_color,
        bg_alpha=bg_alpha,
        clutter_score=best_score,
        mean_luminance=mean_lum,
        alignment=alignment,
    )

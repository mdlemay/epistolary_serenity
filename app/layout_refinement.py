"""Measure individual photos with Ollama and balance them with the local solver."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from statistics import median
from threading import Event
from typing import Callable

from app.layout_engine import compute_two_page_layout
from app.models import CollageConfig, OllamaSettings, PhotoItem, PlacedPhoto
from app.ollama_ai import estimate_photo_subject_size, normalize_host_url
from app.subject_layout import bounded_subject_size, equalize_subject_sizes

SubjectSizeCache = dict[tuple[Path, int, int, str, str, int], tuple[str, float]]


@dataclass
class RefinementResult:
    layout: list[PlacedPhoto] | None = None
    estimated: int = 0
    before: float = 0.0
    after: float = 0.0


def _spread(layout: list[PlacedPhoto], sizes: dict[str, float]) -> float:
    apparent = [sizes[p.photo.id] * min(p.width_in, p.height_in) for p in layout]
    middle = median(apparent)
    return sum(abs(size - middle) for size in apparent) / len(apparent)


def refine_collage_layout(
    selected: list[tuple[PhotoItem, str]],
    config: CollageConfig,
    settings: OllamaSettings,
    *,
    cache: SubjectSizeCache | None = None,
    cancel_event: Event | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> RefinementResult:
    if len(selected) < 2:
        raise ValueError("Select at least two photos to compare subject sizes.")
    cancelled = cancel_event.is_set if cancel_event is not None else lambda: False
    sizes: dict[str, float] = {}
    cache = cache if cache is not None else {}
    host = normalize_host_url(settings.host_url)
    for index, (photo, _) in enumerate(selected):
        if cancelled():
            return RefinementResult()
        if progress is not None:
            progress(index, len(selected), f"Measuring subject size {index + 1}/{len(selected)}: {photo.path.name}")
        try:
            stat = photo.path.stat()
            key = (photo.path, stat.st_mtime_ns, stat.st_size, host, settings.model, settings.max_image_px)
            if key not in cache:
                cache[key] = estimate_photo_subject_size(photo, settings)
            sizes[photo.id] = bounded_subject_size(*cache[key])
        except (RuntimeError, ValueError, OSError) as exc:
            if cancelled():
                return RefinementResult()
            raise RuntimeError(f"Could not measure {photo.path.name}: {exc}") from exc

    if cancelled():
        return RefinementResult()
    if progress is not None:
        progress(len(selected), len(selected), "Equalizing subject sizes and laying out pages")
    # Compare against the ordinary BRIC layout, and keep it if no refined split can be placed.
    baseline = compute_two_page_layout(selected, config)
    if cancelled():
        return RefinementResult()
    def report(done: int, total: int, message: str) -> None:
        if progress is not None:
            progress(len(selected), len(selected), message)

    balanced = equalize_subject_sizes(
        baseline, config, sizes, selected=selected, cancel_event=cancel_event, progress=report,
    )
    if cancelled():
        return RefinementResult()
    return RefinementResult(balanced, len(sizes), _spread(baseline, sizes), _spread(balanced, sizes))

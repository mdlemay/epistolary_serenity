"""Lay photos out with BRIC, optionally equalizing printed subject sizes.

Photo files on disk are never modified. Changing a subject's printed size only
changes the rectangle assigned to that photo on the collage page.
"""

from __future__ import annotations

from threading import Event
from typing import Callable

from app.bric_layout import layout_page
from app.models import CollageConfig, PhotoItem, PlacedPhoto

SUBJECT_SIZE_MIN = 0.12
SUBJECT_SIZE_MAX = 0.45
DEFAULT_SUBJECT_SIZE = 0.25


def bounded_subject_size(kind: str, fraction: float) -> float:
    """Map a measured linear size to a bounded, face-equivalent visibility score."""
    if kind == "none":
        return DEFAULT_SUBJECT_SIZE
    # Letters can be readable at around one third the size of a face. Compare
    # legibility, not equal absolute inches of lettering and facial features.
    adjusted = 3 * fraction if kind == "text" else fraction
    return min(SUBJECT_SIZE_MAX, max(SUBJECT_SIZE_MIN, adjusted))


def _page_top(slide_index: int, config: CollageConfig) -> float:
    extra = config.title_height_in + config.gutter_in if slide_index == 0 and config.has_title else 0.0
    return config.margin_in + extra


def _ordered(selected: list[tuple[PhotoItem, str]]) -> list[tuple[PhotoItem, str]]:
    return sorted(selected, key=lambda item: (item[0].taken_at, item[0].id))


def _filled_sizes(
    selected: list[tuple[PhotoItem, str]], subject_sizes: dict[str, float] | None,
) -> dict[str, float]:
    if subject_sizes is None:
        return {photo.id: DEFAULT_SUBJECT_SIZE for photo, _ in selected}
    return {
        photo.id: subject_sizes.get(photo.id, DEFAULT_SUBJECT_SIZE)
        for photo, _ in selected
    }


def _cut_together(ordered: list[tuple[PhotoItem, str]], cut: int) -> float:
    """Same-day photos matter more for keeping a split from landing inside an event."""
    hours = (ordered[cut][0].taken_at - ordered[cut - 1][0].taken_at).total_seconds() / 3600
    return 1.0 / (1.0 + hours / 12.0)


def _target_area(photo: PhotoItem, subject: float) -> float:
    """Relative printed area that would make this photo's subject match the others.

    A smaller measured subject asks for a larger photo. BRIC treats these areas
    as targets, not as hard size constraints.
    """
    short = 1.0 / max(subject, SUBJECT_SIZE_MIN)
    aspect = photo.aspect_ratio
    if aspect >= 1.0:
        return aspect * short * short
    return short * (short / aspect)


def _page_cuts(ordered: list[tuple[PhotoItem, str]]) -> list[int]:
    count = len(ordered)
    if count <= 1:
        return [count]
    minimum = max(1, (count + 2) // 3)
    cuts = list(range(minimum, count - minimum + 1))
    if not cuts:
        return [count // 2]
    # Prefer splits that fall in a time gap, so an event stays on one page.
    ranked = sorted(
        cuts,
        key=lambda cut: (
            (ordered[cut][0].taken_at - ordered[cut - 1][0].taken_at).total_seconds(),
            -abs(2 * cut - count),
        ),
        reverse=True,
    )
    chosen = []
    for cut in (count // 2, *ranked[:4]):
        if cut not in chosen and minimum <= cut <= count - minimum:
            chosen.append(cut)
    return chosen or [count // 2]


def _place_group(
    items: list[tuple[PhotoItem, str]],
    subject_sizes: dict[str, float],
    slide: int,
    left: float,
    top: float,
    width: float,
    height: float,
    spacing: float,
) -> list[PlacedPhoto] | None:
    photos = [(photo.aspect_ratio, 1.0) for photo, _ in items]
    areas = [_target_area(photo, subject_sizes[photo.id]) for photo, _ in items]
    boxes = layout_page(photos, areas, width, height, spacing)
    if boxes is None:
        return None
    placed = []
    for (photo, caption), (box_left, box_top, box_w, box_h) in zip(items, boxes):
        placed.append(PlacedPhoto(photo, caption, slide, left + box_left, top + box_top, box_w, box_h))
    return placed


def _layout_page(
    items: list[tuple[PhotoItem, str]],
    subject_sizes: dict[str, float],
    config: CollageConfig,
    slide: int,
) -> list[PlacedPhoto] | None:
    """Lay out one page in chronological order so nearby dates stay together."""
    if not items:
        return []
    top = _page_top(slide, config)
    width = config.slide_width_in - 2 * config.margin_in
    height = config.slide_height_in - config.margin_in - top
    return _place_group(items, subject_sizes, slide, config.margin_in, top, width, height, config.gutter_in)


def _coverage(layout: list[PlacedPhoto], config: CollageConfig) -> float:
    page = config.slide_width_in * config.slide_height_in
    return sum(placed.width_in * placed.height_in for placed in layout) / (2 * page)


def layout_two_pages(
    selected: list[tuple[PhotoItem, str]],
    config: CollageConfig,
    subject_sizes: dict[str, float] | None = None,
    *,
    cancel_event: Event | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[PlacedPhoto] | None:
    """Lay out both pages with BRIC, clustering photos by time."""
    if not selected:
        return []
    ordered = _ordered(selected)
    sizes = _filled_sizes(ordered, subject_sizes)
    if len(ordered) == 1:
        return _layout_page(ordered, sizes, config, 0)
    best: list[PlacedPhoto] | None = None
    best_score = float("-inf")
    cuts = _page_cuts(ordered)
    for index, cut in enumerate(cuts):
        if cancel_event is not None and cancel_event.is_set():
            return None
        if progress is not None:
            progress(index, len(cuts), f"Laying out chronological split {index + 1}/{len(cuts)}")
        front = _layout_page(ordered[:cut], sizes, config, 0)
        back = _layout_page(ordered[cut:], sizes, config, 1)
        if front is None or back is None:
            continue
        candidate = front + back
        coverage = _coverage(candidate, config)
        imbalance = abs(len(front) - len(back)) / len(candidate)
        # Keep the pages similarly filled, and avoid splitting an event when a
        # nearby time gap can take the page break instead.
        score = coverage - 0.25 * imbalance - 0.16 * _cut_together(ordered, cut)
        if score > best_score:
            best = candidate
            best_score = score
    return best


def equalize_subject_sizes(
    layout: list[PlacedPhoto],
    config: CollageConfig,
    subject_sizes: dict[str, float],
    *,
    selected: list[tuple[PhotoItem, str]] | None = None,
    cancel_event: Event | None = None,
    progress: Callable[[int, int, str], None] | None = None,
) -> list[PlacedPhoto]:
    """Equalize subject sizes, cluster photos by time, and lay out each page with BRIC."""
    if len(layout) < 2:
        return layout
    if selected is None:
        selected = [(placed.photo, placed.caption) for placed in layout]
    placed = layout_two_pages(
        selected, config, subject_sizes, cancel_event=cancel_event, progress=progress,
    )
    return placed if placed is not None else layout

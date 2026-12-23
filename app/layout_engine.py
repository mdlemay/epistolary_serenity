"""Build a dense, chronological two-page layout with uncropped photos."""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import accumulate, pairwise

import z3

from app.models import PRINT_DPI, CollageConfig, PhotoItem, PlacedPhoto
from app.mosaic_layout import MosaicPlanner

_QUALITY_SCALE = 10_000
_SOLVER_TIMEOUT_MS = 1_000


@dataclass(frozen=True)
class _Page:
    index: int
    left: float
    top: float
    width: float
    height: float
    gutter: float


@dataclass
class _Plan:
    cut: int
    placements: list[PlacedPhoto]
    coverage: int
    quality: int


def _closeness(before: PhotoItem, after: PhotoItem) -> float:
    """Same-day photos matter more for proximity than photos weeks apart."""
    hours = (after.taken_at - before.taken_at).total_seconds() / 3600
    return 1.0 / (1.0 + hours / 12.0)


def _partition(
    max_heights: list[list[float]], gaps: list[float], count: int, ideal: float, break_weight: float,
) -> tuple[int, ...]:
    """Find promising contiguous row boundaries for a fixed number of rows."""
    n = len(max_heights)
    dp = [math.inf] * (n + 1)
    dp[0] = 0.0
    parents = []
    for r in range(1, count + 1):
        costs = [math.inf] * (n + 1)
        starts = [0] * (n + 1)
        for start in range(r - 1, n):
            if not math.isfinite(dp[start]):
                continue
            boundary = break_weight * gaps[start - 1] if start else 0
            for end in range(start + 1, n - (count - r) + 1):
                max_height = max_heights[start][end]
                if max_height <= 0:
                    break
                cost = dp[start] + math.log(max_height / ideal) ** 2 + boundary
                if cost < costs[end]:
                    costs[end], starts[end] = cost, start
        dp = costs
        parents.append(starts)
    if not math.isfinite(dp[n]):
        return ()
    breaks = [n]
    for starts in reversed(parents):
        breaks.append(starts[breaks[-1]])
    return tuple(reversed(breaks))


def _candidate_heights(limits: list[float], available: float) -> list[list[float]]:
    total = sum(limits)
    if total <= available:
        return [limits]
    proportional = [height * (available / total) for height in limits]
    # Also try filling the narrowest rows to width and sharing the leftover
    # height equally among the taller rows.
    remaining = available
    cap = max(limits)
    for i, height in enumerate(sorted(limits)):
        cap = remaining / (len(limits) - i)
        if height >= cap:
            break
        remaining -= height
    return [proportional, [min(height, cap) for height in limits]]


def _place_rows(
    items: list[tuple[PhotoItem, str]], aspects: list[float], breaks: tuple[int, ...],
    heights: list[float], page: _Page,
) -> list[PlacedPhoto]:
    placed = []
    y = page.top
    for (start, end), height in zip(pairwise(breaks), heights):
        row_width = height * sum(aspects[start:end]) + page.gutter * (end - start - 1)
        x = page.left + max(0.0, page.width - row_width) / 2
        for i in range(start, end):
            photo, caption = items[i]
            width = aspects[i] * height
            placed.append(PlacedPhoto(photo, caption, page.index, x, y, width, height))
            x += width + page.gutter
        y += height + page.gutter
    return placed


def _scale_cost(placement: PlacedPhoto) -> float:
    """Prefer sizes near the source's native size at print resolution."""
    if placement.photo.width <= 0 or placement.photo.height <= 0:
        return 0.0
    octaves = math.log2(placement.width_in * PRINT_DPI / placement.photo.width)
    if octaves > 0:
        # Enlarging low-resolution photos loses more detail than reducing them.
        return 0.17 * min(4.0, octaves)
    return 0.06 * min(4.0, -octaves)


def _score_plan(placed: list[PlacedPhoto], gaps: list[float], page: _Page, cut: int, cut_cost: int) -> _Plan:
    coverage = sum(p.width_in * p.height_in for p in placed) / (page.width * page.height)
    distance = sum(
        gap * math.hypot(
            a.left_in + a.width_in / 2 - b.left_in - b.width_in / 2,
            a.top_in + a.height_in / 2 - b.top_in - b.height_in / 2,
        )
        for gap, (a, b) in zip(gaps, pairwise(placed))
    ) / (math.hypot(page.width, page.height) * max(1, len(placed) - 1))
    tiny = sum(max(0.0, 1.0 - min(p.width_in, p.height_in)) for p in placed) / len(placed)
    resizing = sum(_scale_cost(p) for p in placed) / len(placed)
    quality = round(_QUALITY_SCALE * (coverage - 0.16 * distance - 0.12 * tiny - resizing)) - cut_cost
    return _Plan(cut, placed, round(_QUALITY_SCALE * coverage), quality)


def _page_options(
    items: list[tuple[PhotoItem, str]], cut: int, page: _Page, cut_cost: int,
    mosaic: MosaicPlanner, start_index: int,
) -> list[_Plan]:
    """Build feasible, aspect-preserving plans for Z3's discrete optimization."""
    n = len(items)
    if not n:
        return [_Plan(cut, [], 0, 0)]
    aspects = [photo.aspect_ratio for photo, _ in items]
    gaps = [_closeness(a[0], b[0]) for a, b in pairwise(items)]
    prefix = list(accumulate(aspects, initial=0.0))
    limits = [
        [0.0] * (start + 1) + [
            (page.width - page.gutter * (end - start - 1)) / (prefix[end] - prefix[start])
            for end in range(start + 1, n + 1)
        ]
        for start in range(n)
    ]
    options = [
        _score_plan(placed, gaps, page, cut, cut_cost)
        for placed in mosaic.placements(
            start_index, start_index + n, page.index, page.left, page.top, page.width, page.height,
        )
    ]
    seen = set()
    for rows in range(1, min(n, max(8, math.ceil(n / 5))) + 1):
        usable = page.height - page.gutter * (rows - 1)
        if usable <= 0:
            break
        partitions = dict.fromkeys(
            _partition(limits, gaps, rows, usable / rows, weight) for weight in (0.0, 0.9)
        )
        for breaks in partitions:
            if not breaks:
                continue
            for heights in _candidate_heights([limits[a][b] for a, b in pairwise(breaks)], usable):
                variant = (breaks, tuple(round(height, 9) for height in heights))
                if variant in seen:
                    continue
                seen.add(variant)
                placed = _place_rows(items, aspects, breaks, heights, page)
                options.append(_score_plan(placed, gaps, page, cut, cut_cost))
    # Keep both the densest and the strongest proximity/readability trade-offs for each cut.
    if not options:
        return []
    by_quality = sorted(options, key=lambda plan: plan.quality, reverse=True)
    densest = max(options, key=lambda plan: plan.coverage)
    keep = by_quality[:3]
    return keep if densest in keep else [*keep, densest]


def _compatible_pairs(front: list[_Plan], back: list[_Plan]) -> list[tuple[int, int, int]]:
    return [
        (i, j, 10 * (a.quality + b.quality) - abs(a.coverage - b.coverage))
        for i, a in enumerate(front)
        for j, b in enumerate(back)
        if a.cut == b.cut
    ]


def _choose_plans(front: list[_Plan], back: list[_Plan]) -> tuple[_Plan, _Plan]:
    """Optimize across both sides, requiring a shared chronological page boundary."""
    ctx = z3.Context()
    solver = z3.Optimize(ctx=ctx)
    solver.set(timeout=_SOLVER_TIMEOUT_MS)
    front_index, back_index, objective = z3.Ints("front back quality", ctx=ctx)
    # Compile the geometry into a finite table. Z3 optimizes only compatible
    # pairs; the score rewards coverage on both sides without an uneven fill.
    pairs = _compatible_pairs(front, back)
    solver.add(z3.Or([
        z3.And(front_index == i, back_index == j, objective == score * len(pairs) - rank)
        for rank, (i, j, score) in enumerate(pairs)
    ]))
    solver.maximize(objective)
    if solver.check() == z3.sat:
        model = solver.model()
        return front[model.eval(front_index).as_long()], back[model.eval(back_index).as_long()]
    # The finite feasible plans are also a bounded fallback if Z3 reaches its time limit.
    i, j, _ = max(pairs, key=lambda pair: pair[2])
    return front[i], back[j]


def _build_plans(
    selected_items: list[tuple[PhotoItem, str]], config: CollageConfig,
) -> tuple[list[_Plan], list[_Plan]]:
    ordered = sorted(selected_items, key=lambda item: (item[0].taken_at, item[0].id))
    n = len(ordered)
    margin, gutter = config.margin_in, config.gutter_in
    title_height = config.title_height_in + gutter if config.has_title else 0.0
    width = config.slide_width_in - 2 * margin
    height = config.slide_height_in - 2 * margin
    if min(margin, gutter, title_height) < 0 or min(width, height - title_height) <= 0:
        raise ValueError("The page settings leave no room for photos.")
    front_page = _Page(0, margin, margin + title_height, width, height - title_height, gutter)
    back_page = _Page(1, margin, margin, width, height, gutter)

    closeness = [_closeness(a[0], b[0]) for a, b in pairwise(ordered)]
    mosaic = MosaicPlanner(ordered, closeness, gutter)

    def cut_cost(cut: int) -> int:
        if cut == n:
            return 0
        together = closeness[cut - 1]
        imbalance = abs(2 * cut - n) / n
        return round(_QUALITY_SCALE * (0.16 * together + 0.10 * imbalance))

    # Allow an uneven split to keep events together, but put photos on both
    # sides and keep each side reasonably populated.
    minimum = max(1, (n + 2) // 3)
    cuts = [1] if n == 1 else list(range(minimum, n - minimum + 1))
    if not cuts:
        cuts = [n // 2]
    if len(cuts) > 21:
        nearest = sorted(cuts, key=lambda cut: abs(n - 2 * cut))[:11]
        best_gaps = sorted(cuts, key=cut_cost)[:10]
        cuts = sorted(set(nearest + best_gaps))

    front, back = [], []
    for cut in cuts:
        first = _page_options(ordered[:cut], cut, front_page, cut_cost(cut), mosaic, 0)
        second = _page_options(ordered[cut:], cut, back_page, 0, mosaic, cut)
        if first and second:
            front.extend(first)
            back.extend(second)
    if not front:
        raise ValueError("The photos cannot fit on two pages with the current margins and spacing.")
    return front, back


def _validate_page(config: CollageConfig) -> None:
    margin, gutter = config.margin_in, config.gutter_in
    title_height = config.title_height_in + gutter if config.has_title else 0.0
    width = config.slide_width_in - 2 * margin
    height = config.slide_height_in - 2 * margin
    if min(margin, gutter, title_height) < 0 or min(width, height - title_height) <= 0:
        raise ValueError("The page settings leave no room for photos.")


def compute_z3_two_page_layout(
    selected_items: list[tuple[PhotoItem, str]], config: CollageConfig,
) -> list[PlacedPhoto]:
    """Pack photos with chronological rows and mosaics, then choose both pages with Z3."""
    if not selected_items:
        return []
    front, back = _build_plans(selected_items, config)
    first, second = _choose_plans(front, back)
    return first.placements + second.placements


def compute_two_page_layout(
    selected_items: list[tuple[PhotoItem, str]], config: CollageConfig,
) -> list[PlacedPhoto]:
    """Pack intact photo rectangles with BRIC, falling back to the Z3 planner."""
    if not selected_items:
        return []
    _validate_page(config)
    from app.subject_layout import layout_two_pages

    placed = layout_two_pages(selected_items, config)
    if placed is not None:
        return placed
    return compute_z3_two_page_layout(selected_items, config)



"""Generate chronological mosaics with mixed horizontal and vertical photo splits."""

from __future__ import annotations

import math
from dataclasses import dataclass

from app.models import PRINT_DPI, PhotoItem, PlacedPhoto


@dataclass(frozen=True, slots=True)
class _Tile:
    # With a fixed gutter, width is still affine in height. This lets a parent
    # match its children's edges without any cropping or independent x/y scaling.
    aspect: float
    offset: float
    min_height: float
    start: int
    count: int
    log_native_height: float
    scale_variance: float = 0.0
    separation: float = 0.0
    side_by_side: bool = False
    children: tuple[_Tile, _Tile] | None = None

    def width(self, height: float) -> float:
        return self.aspect * height + self.offset


class MosaicPlanner:
    """Keep promising aspect ratios for each contiguous chronological span."""

    def __init__(self, items: list[tuple[PhotoItem, str]], closeness: list[float], gutter: float) -> None:
        self.items = items
        self.closeness = closeness
        self.gutter = gutter
        self._cache: dict[tuple[int, int], list[_Tile]] = {}

    def _combine(self, a: _Tile, b: _Tile, cut: int, side_by_side: bool) -> _Tile:
        if side_by_side:
            aspect = a.aspect + b.aspect
            offset = a.offset + b.offset + self.gutter
            min_height = max(a.min_height, b.min_height)
            a_ideal, b_ideal = a.log_native_height, b.log_native_height
        else:
            aspect = 1 / (1 / a.aspect + 1 / b.aspect)
            offset = aspect * (a.offset / a.aspect + b.offset / b.aspect - self.gutter)
            min_width = max(a.width(a.min_height), b.width(b.min_height))
            min_height = (min_width - offset) / aspect
            a_ideal = a.log_native_height + math.log2(a.aspect / aspect)
            b_ideal = b.log_native_height + math.log2(b.aspect / aspect)
        count = a.count + b.count
        share = a.count / count
        mean = share * a_ideal + (1 - share) * b_ideal
        variance = (
            share * a.scale_variance + (1 - share) * b.scale_variance
            + share * (1 - share) * (a_ideal - b_ideal) ** 2
        )
        separation = a.separation + b.separation + self.closeness[cut - 1] * math.log2(count)
        return _Tile(aspect, offset, min_height, a.start, count, mean, variance, separation, side_by_side, (a, b))

    def _tiles(self, start: int, end: int) -> list[_Tile]:
        key = (start, end)
        if key in self._cache:
            return self._cache[key]
        n = end - start
        if n == 1:
            photo = self.items[start][0]
            natural_height = photo.height / PRINT_DPI if photo.height > 0 else 2.0
            result = [_Tile(photo.aspect_ratio, 0.0, 0.0, start, 1, math.log2(natural_height))]
        else:
            if n <= 6:
                cuts = range(start + 1, end)
            else:
                gap = min(range(start + 2, end - 1), key=lambda i: self.closeness[i - 1])
                cuts = sorted({start + 1, start + n // 3, start + n // 2, end - n // 3, end - 1, gap})
            # Keep one representative per half-octave of aspect ratio. This
            # bounds the search and retains both wide and tall alternatives.
            best: dict[int, tuple[float, _Tile]] = {}
            for cut in cuts:
                for a in self._tiles(start, cut):
                    for b in self._tiles(cut, end):
                        for side_by_side in (True, False):
                            tile = self._combine(a, b, cut, side_by_side)
                            ratio = math.log2(tile.aspect)
                            bucket = min(3, max(-3, round(ratio * 2)))
                            quality = tile.scale_variance + 0.15 * tile.separation / n + 0.07 * abs(ratio - bucket / 2)
                            if bucket not in best or quality < best[bucket][0]:
                                best[bucket] = quality, tile
            result = [tile for _, tile in best.values()]
        self._cache[key] = result
        return result

    def placements(
        self, start: int, end: int, slide: int, left: float, top: float, width: float, height: float,
    ) -> list[list[PlacedPhoto]]:
        variants = []
        for tile in self._tiles(start, end):
            fit_height = min(height, (width - tile.offset) / tile.aspect)
            if fit_height <= tile.min_height + 1e-8:
                continue
            placed = []
            self._place(tile, slide, left + max(0.0, width - tile.width(fit_height)) / 2, top, fit_height, placed)
            variants.append(placed)
        return variants

    def _place(self, tile: _Tile, slide: int, x: float, y: float, height: float, placed: list[PlacedPhoto]) -> None:
        width = tile.width(height)
        if tile.children is None:
            photo, caption = self.items[tile.start]
            placed.append(PlacedPhoto(photo, caption, slide, x, y, width, height))
            return
        a, b = tile.children
        if tile.side_by_side:
            self._place(a, slide, x, y, height, placed)
            self._place(b, slide, x + a.width(height) + self.gutter, y, height, placed)
        else:
            a_height = (width - a.offset) / a.aspect
            b_height = (width - b.offset) / b.aspect
            self._place(a, slide, x, y, a_height, placed)
            self._place(b, slide, x, y + a_height + self.gutter, b_height, placed)

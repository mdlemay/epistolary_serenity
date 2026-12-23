"""Lay out photos with blocked recursive image composition (BRIC).

Each candidate layout is a binary tree. A vertical cut places the two child
boxes side by side with equal heights. A horizontal cut stacks them with equal
widths. Photo widths come from a linear system built from those constraints.
The search adds photos in the given order and keeps the four highest-scoring
trees at each step. A larger relative area asks for a larger printed photo.

References
----------
C. B. Atkins, "Blocked recursive image composition," in Proc. 16th ACM
    Int. Conf. Multimedia (MM '08), Vancouver, BC, Canada, 2008, pp. 821-824.
    doi: 10.1145/1459359.1459496
C. B. Atkins, "Adaptive photo collection page layout," in Proc. Int. Conf.
    Image Processing (ICIP '04), Singapore, 2004, pp. 2897-2900.
    doi: 10.1109/ICIP.2004.1421718
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_CARRY = 4
_EPS = 1e-8


@dataclass
class _Node:
    photo: int | None = None
    vertical: bool = False
    left: _Node | None = None
    right: _Node | None = None

    @property
    def is_leaf(self) -> bool:
        return self.photo is not None


@dataclass(frozen=True)
class _Box:
    width_ids: tuple[int, ...]
    height_ids: tuple[int, ...]


def _aspects(photos: list[tuple[float, float]]) -> list[float]:
    return [width / height for width, height in photos]


def _measure(node: _Node, aspects: list[float], spacing: float) -> tuple[_Box, float, float]:
    """Return leaf paths and the box size when every photo width is 1."""
    if node.is_leaf:
        assert node.photo is not None
        aspect = aspects[node.photo]
        return _Box((node.photo,), (node.photo,)), 1.0, 1.0 / aspect
    assert node.left is not None and node.right is not None
    left_box, left_w, left_h = _measure(node.left, aspects, spacing)
    right_box, right_w, right_h = _measure(node.right, aspects, spacing)
    if node.vertical:
        width_ids = left_box.width_ids + right_box.width_ids
        height_ids = left_box.height_ids if len(left_box.height_ids) <= len(right_box.height_ids) else right_box.height_ids
        return _Box(width_ids, height_ids), left_w + right_w + spacing, max(left_h, right_h)
    width_ids = left_box.width_ids if len(left_box.width_ids) <= len(right_box.width_ids) else right_box.width_ids
    height_ids = left_box.height_ids + right_box.height_ids
    return _Box(width_ids, height_ids), max(left_w, right_w), left_h + right_h + spacing


def _constraints(node: _Node, aspects: list[float], spacing: float) -> list[tuple[bool, tuple[int, ...], tuple[int, ...], float]]:
    """Equal-height or equal-width constraints for every interior cut."""
    if node.is_leaf:
        return []
    assert node.left is not None and node.right is not None
    rows = _constraints(node.left, aspects, spacing) + _constraints(node.right, aspects, spacing)
    left_box, _, _ = _measure(node.left, aspects, spacing)
    right_box, _, _ = _measure(node.right, aspects, spacing)
    if node.vertical:
        rows.append((True, left_box.height_ids, right_box.height_ids, 0.0))
    else:
        rows.append((False, left_box.width_ids, right_box.width_ids, 0.0))
    return rows


def _solve(node: _Node, aspects: list[float], canvas_w: float, canvas_h: float, spacing: float) -> list[float] | None:
    """Solve for photo widths, fitting the layout inside the canvas."""
    count = len(aspects)
    rows = _constraints(node, aspects, spacing)
    root, _, _ = _measure(node, aspects, spacing)
    best: list[float] | None = None
    best_fill = -1.0
    for fit_height in (True, False):
        matrix = np.zeros((count, count))
        rhs = np.zeros(count)
        equations = list(rows)
        if fit_height:
            fixed = spacing * max(0, len(root.height_ids) - 1)
            equations.append((True, root.height_ids, (), canvas_h - fixed))
        else:
            fixed = spacing * max(0, len(root.width_ids) - 1)
            equations.append((False, root.width_ids, (), canvas_w - fixed))
        if len(equations) != count:
            continue
        for index, (is_height, positive, negative, result) in enumerate(equations):
            for photo in positive:
                matrix[index, photo] += (1.0 / aspects[photo]) if is_height else 1.0
            for photo in negative:
                matrix[index, photo] -= (1.0 / aspects[photo]) if is_height else 1.0
            rhs[index] = result
        try:
            widths = np.linalg.solve(matrix, rhs)
        except np.linalg.LinAlgError:
            continue
        if np.any(widths <= _EPS):
            continue
        box, width, height = _box_size(node, aspects, widths.tolist(), spacing)
        if width > canvas_w + 1e-6 or height > canvas_h + 1e-6:
            continue
        fill = (width * height) / (canvas_w * canvas_h)
        if fill > best_fill:
            best_fill = fill
            best = widths.tolist()
    return best


def _box_size(
    node: _Node, aspects: list[float], widths: list[float], spacing: float,
) -> tuple[_Box, float, float]:
    if node.is_leaf:
        assert node.photo is not None
        width = widths[node.photo]
        return _Box((node.photo,), (node.photo,)), width, width / aspects[node.photo]
    assert node.left is not None and node.right is not None
    left_box, left_w, left_h = _box_size(node.left, aspects, widths, spacing)
    right_box, right_w, right_h = _box_size(node.right, aspects, widths, spacing)
    if node.vertical:
        return (
            _Box(left_box.width_ids + right_box.width_ids, left_box.height_ids),
            left_w + right_w + spacing,
            max(left_h, right_h),
        )
    return (
        _Box(left_box.width_ids, left_box.height_ids + right_box.height_ids),
        max(left_w, right_w),
        left_h + right_h + spacing,
    )


def _place(
    node: _Node,
    aspects: list[float],
    widths: list[float],
    spacing: float,
    left: float,
    top: float,
    placed: list[tuple[float, float, float, float] | None],
) -> tuple[float, float]:
    _, box_w, box_h = _box_size(node, aspects, widths, spacing)
    if node.is_leaf:
        assert node.photo is not None
        width = widths[node.photo]
        height = width / aspects[node.photo]
        placed[node.photo] = (
            left + max(0.0, box_w - width) / 2,
            top + max(0.0, box_h - height) / 2,
            width,
            height,
        )
        return box_w, box_h
    assert node.left is not None and node.right is not None
    if node.vertical:
        child_w, child_h = _place(node.left, aspects, widths, spacing, left, top, placed)
        _place(node.right, aspects, widths, spacing, left + child_w + spacing, top, placed)
    else:
        child_w, child_h = _place(node.left, aspects, widths, spacing, left, top, placed)
        _place(node.right, aspects, widths, spacing, left, top + child_h + spacing, placed)
    return box_w, box_h


def _nodes(node: _Node) -> list[_Node]:
    if node.is_leaf:
        return [node]
    assert node.left is not None and node.right is not None
    return [node, *_nodes(node.left), *_nodes(node.right)]


def _replace(node: _Node, target: _Node, replacement: _Node) -> _Node:
    if node is target:
        return replacement
    if node.is_leaf:
        return node
    assert node.left is not None and node.right is not None
    return _Node(
        vertical=node.vertical,
        left=_replace(node.left, target, replacement),
        right=_replace(node.right, target, replacement),
    )


def _score(
    areas: list[float], relative: list[float], canvas_area: float,
) -> float:
    total = sum(relative)
    score = 0.0
    tiny = 0
    for area, weight in zip(areas, relative):
        ideal = canvas_area * weight / total
        ratio = area / ideal if ideal > 0 else 0.0
        photo_score = min(1.0, ratio)
        if ratio < 0.5:
            photo_score *= ratio / 0.5
        if photo_score < 0.25:
            tiny += 1
        score += photo_score
    return score - 0.35 * tiny


def layout_page(
    photos: list[tuple[float, float]],
    relative_areas: list[float],
    canvas_w: float,
    canvas_h: float,
    spacing: float,
) -> list[tuple[float, float, float, float]] | None:
    """Return photo rectangles in canvas coordinates, or None if no tree fits."""
    if not photos:
        return []
    aspects = _aspects(photos)
    if len(photos) == 1:
        aspect = aspects[0]
        height = min(canvas_h, canvas_w / aspect)
        width = aspect * height
        return [((canvas_w - width) / 2, 0.0, width, height)]

    carried: list[tuple[float, _Node, list[float]]] = []
    first = _Node(photo=0)
    widths = _solve(first, aspects[:1], canvas_w, canvas_h, spacing)
    if widths is None:
        return None
    carried.append((0.0, first, widths))

    for photo in range(1, len(photos)):
        candidates: list[tuple[float, _Node, list[float]]] = []
        partial_aspects = aspects[: photo + 1]
        partial_areas = relative_areas[: photo + 1]
        for _, tree, _ in carried:
            for target in _nodes(tree):
                for vertical in (True, False):
                    grown = _replace(
                        tree,
                        target,
                        _Node(vertical=vertical, left=target, right=_Node(photo=photo)),
                    )
                    solved = _solve(grown, partial_aspects, canvas_w, canvas_h, spacing)
                    if solved is None:
                        continue
                    areas = [width * (width / partial_aspects[index]) for index, width in enumerate(solved)]
                    candidates.append((_score(areas, partial_areas, canvas_w * canvas_h), grown, solved))
        if not candidates:
            return None
        candidates.sort(key=lambda item: item[0], reverse=True)
        carried = []
        seen: set[tuple[float, ...]] = set()
        for score, tree, solved in candidates:
            key = tuple(round(width, 4) for width in solved)
            if key in seen:
                continue
            seen.add(key)
            carried.append((score, tree, solved))
            if len(carried) >= _CARRY:
                break

    _, tree, widths = max(carried, key=lambda item: item[0])
    placed: list[tuple[float, float, float, float] | None] = [None] * len(photos)
    box_w, box_h = _place(tree, aspects, widths, spacing, 0.0, 0.0, placed)
    shift_x = max(0.0, canvas_w - box_w) / 2
    shift_y = 0.0
    result = []
    for item in placed:
        assert item is not None
        left, top, width, height = item
        result.append((left + shift_x, top + shift_y, width, height))
    return result

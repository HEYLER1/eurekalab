"""Experimental word-box refinements applied after TEXTRON's contour extraction.

Boxes are ``(x, y, w, h)`` integer tuples in absolute pixel coordinates.
None of these functions run in the reference pipeline unless explicitly selected.
"""
import numpy as np


def _xyxy(boxes):
    b = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.column_stack([b[:, 0], b[:, 1], b[:, 0] + b[:, 2], b[:, 1] + b[:, 3]])


def nested_mask(boxes, containment=0.7):
    """Boolean array, True for boxes lying at least ``containment`` inside a larger box."""
    if len(boxes) < 2:
        return np.zeros(len(boxes), dtype=bool)
    b = _xyxy(boxes)
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    w = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    h = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    inside = (w * h) / np.maximum(area[:, None], 1)
    larger = (area[None, :] > area[:, None]) | ((area[None, :] == area[:, None]) &
                                                 (np.arange(len(b))[None, :] < np.arange(len(b))[:, None]))
    np.fill_diagonal(inside, 0)
    return ((inside >= containment) & larger).any(axis=1)


def suppress_nested(boxes, containment=0.7):
    """Drop boxes whose area lies at least ``containment`` inside a larger box."""
    drop = nested_mask(boxes, containment)
    return [box for box, d in zip(boxes, drop) if not d]


def merge_line_fragments(boxes, gap=0.3, vertical_overlap=0.6, max_height_ratio=1.6):
    """Union boxes on the same text line separated by a small horizontal gap.

    Two boxes are linked when their vertical ranges overlap by at least
    ``vertical_overlap`` of the shorter height, their heights differ by at most
    ``max_height_ratio``, and the horizontal gap is at most ``gap`` times the
    shorter height (overlapping boxes have a negative gap). Linked groups are
    replaced by their bounding box.
    """
    n = len(boxes)
    if n < 2:
        return list(boxes)
    b = _xyxy(boxes)
    heights = b[:, 3] - b[:, 1]
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    order = np.argsort(b[:, 0])
    for a_pos, i in enumerate(order):
        for j in order[a_pos + 1:]:
            min_h = min(heights[i], heights[j])
            if b[j, 0] - b[i, 2] > gap * max(heights[i], heights[j]):
                # sorted by left edge; later boxes can still overlap i only if
                # they start before i's right edge plus the largest allowed gap
                if b[j, 0] > b[i, 2] + gap * heights.max():
                    break
                continue
            if max(heights[i], heights[j]) > max_height_ratio * max(min_h, 1):
                continue
            v = min(b[i, 3], b[j, 3]) - max(b[i, 1], b[j, 1])
            if v < vertical_overlap * min_h:
                continue
            if b[j, 0] - b[i, 2] <= gap * min_h:
                parent[find(i)] = find(j)
    groups = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    merged = []
    for members in groups.values():
        g = b[members]
        x0, y0, x1, y1 = g[:, 0].min(), g[:, 1].min(), g[:, 2].max(), g[:, 3].max()
        merged.append((int(x0), int(y0), int(x1 - x0), int(y1 - y0)))
    return sorted(merged, key=lambda t: (t[1], t[0]))

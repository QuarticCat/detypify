from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy as np

    from detypify.types import Strokes


def rasterize_strokes(strokes: Strokes | Sequence[np.ndarray], output_size: int):
    """Normalize vector strokes (point lists or ``(n, 2)`` arrays) and rasterize them into a uint8 image."""
    import cv2
    import numpy as np

    # asarray avoids copying strokes that already are float32 arrays (memory-mapped split caches).
    stroke_arrays = [np.asarray(s, dtype=np.float32) for s in strokes if len(s)]
    if not stroke_arrays:
        return np.zeros((output_size, output_size), dtype=np.uint8)

    # Fit the square bounding box around all strokes so the original aspect ratio is preserved.
    all_points = np.vstack(stroke_arrays)
    min_x, min_y = all_points.min(axis=0)
    max_x, max_y = all_points.max(axis=0)
    padding = max(1, round(output_size * 0.04))
    target_size = max(1, output_size - (2 * padding))

    width = max(max_x - min_x, max_y - min_y)
    scale = target_size / width if width > 1e-6 else 1.0  # noqa: PLR2004
    center_x = (min_x + max_x) / 2
    center_y = (min_y + max_y) / 2

    all_points = ((all_points - [center_x, center_y]) * scale) + [output_size / 2, output_size / 2]
    all_points = np.rint(all_points)

    # Restore stroke boundaries after transforming all points in one vectorized operation.
    lengths = [len(a) for a in stroke_arrays]
    split_indices = np.cumsum(lengths)[:-1]
    normalized_strokes = np.split(all_points.astype(np.int32), split_indices)
    # A single vertex has no segment; duplicate it to draw the same round cap as a zero-length stroke.
    normalized_strokes = [np.repeat(stroke, 2, axis=0) if len(stroke) == 1 else stroke for stroke in normalized_strokes]

    canvas = np.zeros((output_size, output_size), dtype=np.uint8)
    if normalized_strokes:
        thickness = max(1, output_size // 25)
        cv2.polylines(canvas, normalized_strokes, isClosed=False, color=255, thickness=thickness, lineType=cv2.LINE_AA)
    return canvas

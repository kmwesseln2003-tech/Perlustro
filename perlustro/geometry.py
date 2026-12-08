"""Small geometry helpers. All points are (x, y) in pixels, y pointing down."""

from __future__ import annotations

import numpy as np


def angle_at(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Included angle ABC in degrees (at point B). Works on (2,) or (N, 2) arrays."""
    ba = np.asarray(a, float) - np.asarray(b, float)
    bc = np.asarray(c, float) - np.asarray(b, float)
    dot = np.sum(ba * bc, axis=-1)
    norm = np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        cos = np.clip(dot / norm, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def fit_circle(points: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares (Kasa) circle fit. Returns (centre, radius). NaN rows are ignored."""
    pts = np.asarray(points, float)
    pts = pts[~np.isnan(pts).any(axis=1)]
    if len(pts) < 3:
        raise ValueError("need at least 3 points to fit a circle")
    x, y = pts[:, 0], pts[:, 1]
    A = np.column_stack([2 * x, 2 * y, np.ones_like(x)])
    b = x**2 + y**2
    (cx, cy, c), *_ = np.linalg.lstsq(A, b, rcond=None)
    r = float(np.sqrt(c + cx**2 + cy**2))
    return np.array([cx, cy]), r


def tilt_from_vertical(top: np.ndarray, bottom: np.ndarray, forward: int) -> np.ndarray:
    """Angle of the segment top->bottom away from straight down, in degrees.

    Positive when `bottom` is ahead of `top` in the riding direction.
    `forward` is +1 if the rider faces image-right, -1 if image-left.
    """
    d = np.asarray(bottom, float) - np.asarray(top, float)
    return np.degrees(np.arctan2(d[..., 0] * forward, d[..., 1]))


def elevation_from_horizontal(low: np.ndarray, high: np.ndarray) -> np.ndarray:
    """Angle of low->high above horizontal in degrees (image y points down)."""
    d = np.asarray(high, float) - np.asarray(low, float)
    return np.degrees(np.arctan2(-d[..., 1], np.abs(d[..., 0])))

"""Diagonal (three-quarter) camera views.

A diagonal camera sees the bike at an angle, so side-view angles come out
distorted. It also sees both sides of the body, so it can measure widths. Under
a weak-perspective camera that is level with the rider and turned by angle θ
from straight-on:

    image x = forward · sinθ + lateral · cosθ,   image y = height

* The thigh and shin keep their length while they swing through the pedal
  stroke, but only their forward part is squeezed by sinθ. Finding the sinθ that
  keeps both lengths constant gives the camera angle with no calibration. (The
  foot's path isn't a true circle because of ankling, so it can't be used.)
* A left/right pair of joints sits at the same forward position on average
  over whole pedal strokes, or at every moment for the arms and torso. So the
  gap between them in the image is 2 · halfwidth · cosθ, which gives the width.
* Once θ and each joint's lateral offset are known, the forward position comes
  back as (image x − lateral · cosθ) / sinθ. That recovers a true side view,
  which the normal side analysis then scores.

Assumes the camera is roughly level with the hips and far enough away that
near/far size differences are small (3 m or more).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from .analysis import _clean, pick_side
from .pose import PoseTrack

PAIRS = ("shoulder", "elbow", "wrist", "hip", "knee", "ankle", "heel", "foot_index")


@dataclass
class Diagonal:
    near: str                    # body side nearer the camera
    sin: float                   # sinθ (1 = side-on, 0 = head-on)
    angle_deg: float             # camera angle away from side-on (0 = side view, 90 = head-on)
    centre_x: float              # pedal-circle centre, image x (px)
    halfwidth_px: dict[str, float] = field(default_factory=dict)   # joint -> lateral half-width, px
    lateral_px: dict[str, float] = field(default_factory=dict)     # near joint -> image x shift (px)


def fit_axis_ellipse(pts: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Axis-aligned ellipse through 2D points: centre, horizontal and vertical semi-axes."""
    p = pts[~np.isnan(pts).any(axis=1)]
    u, v = p[:, 0], p[:, 1]
    M = np.column_stack([u**2, v**2, u, v])
    A, C, D, E = np.linalg.lstsq(M, np.ones(len(p)), rcond=None)[0]
    u0, v0 = -D / (2 * A), -E / (2 * C)
    G = 1 + A * u0**2 + C * v0**2
    return np.array([u0, v0]), float(np.sqrt(G / A)), float(np.sqrt(G / C))


def camera_sin(hip: np.ndarray, knee: np.ndarray, ankle: np.ndarray) -> float:
    """sinθ from constant thigh and shin lengths: (du/s)² + dv² = L² for each segment.
    Linear least squares in 1/s², L_thigh², L_shin²."""
    rows, rhs = [], []
    for k, (a, b) in enumerate(((hip, knee), (knee, ankle))):
        d = b - a
        ok = ~np.isnan(d).any(axis=1)
        du, dv = d[ok, 0], d[ok, 1]
        scale = np.nanmedian(du**2 + dv**2) or 1.0      # weight both segments alike
        for x, y in zip(du, dv):
            r = [x * x, 0.0, 0.0]
            r[1 + k] = -1.0
            rows.append(np.array(r) / scale)
            rhs.append(-y * y / scale)
    p = np.linalg.lstsq(np.array(rows), np.array(rhs), rcond=None)[0][0]
    return float(1 / np.sqrt(p)) if p > 0 else 1.0


def measure(track: PoseTrack) -> Diagonal:
    near = pick_side(track)
    far = "right" if near == "left" else "left"
    smooth = max(1, int(round(track.fps / 15)))
    N = {j: _clean(track.xy[near][j], track.visibility[near][j], smooth) for j in PAIRS}
    F = {j: _clean(track.xy[far][j], track.visibility[far][j], smooth) for j in PAIRS}
    pedal = (N["heel"] + N["foot_index"]) / 2
    centre, _, _ = fit_axis_ellipse(pedal)
    s = float(np.clip(camera_sin(N["hip"], N["knee"], N["ankle"]), 0.15, 1.0))
    c = float(np.sqrt(1 - s * s))
    half, shift = {}, {}
    # sign: which way "towards the camera" moves a point in the image
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)   # a joint hidden all the time gives NaN
        gaps = {j: float(np.nanmean(N[j][:, 0] - F[j][:, 0])) for j in PAIRS}
    sign = np.sign(np.nansum(list(gaps.values()))) or 1.0
    for j in PAIRS:
        g = gaps[j] * sign
        hw = max(g, 0.0) / (2 * c) if c > 0.05 else np.nan
        half[j] = hw
        shift[j] = sign * hw * c       # how far the near joint sits from the sagittal plane, in image x
    return Diagonal(near, s, float(np.degrees(np.arccos(s))), float(centre[0]), half, shift)


def to_side_view(track: PoseTrack, d: Diagonal) -> PoseTrack:
    """A track with both sides' joints moved back into a true side view."""
    xy = {}
    for side in ("left", "right"):
        sgn = 1.0 if side == d.near else -1.0
        xy[side] = {}
        for j, v in track.xy[side].items():
            w = d.lateral_px.get(j, 0.0)
            if not np.isfinite(w):
                w = 0.0
            out = v.copy()
            out[:, 0] = d.centre_x + (v[:, 0] - sgn * w - d.centre_x) / d.sin
            xy[side][j] = out
    return replace(track, xy=xy)


def to_image(points: np.ndarray, joint: str, d: Diagonal) -> np.ndarray:
    """Map side-view coordinates of a near-side joint back onto the diagonal image (for drawing)."""
    out = np.array(points, float, copy=True)
    w = d.lateral_px.get(joint, d.lateral_px.get("ankle" if joint in ("pedal", "bottom_bracket") else joint, 0.0))
    if not np.isfinite(w):
        w = 0.0
    if joint == "bottom_bracket":
        w = 0.0
    out[..., 0] = d.centre_x + (out[..., 0] - d.centre_x) * d.sin + w
    return out


def widths_m(d: Diagonal, m_per_px_side: float) -> dict[str, float]:
    """Full widths in metres (centre to centre of the left and right joints).

    m_per_px_side: scale of the corrected side view (from segment lengths)."""
    return {j: 2 * v * m_per_px_side for j, v in d.halfwidth_px.items() if np.isfinite(v) and v > 0}

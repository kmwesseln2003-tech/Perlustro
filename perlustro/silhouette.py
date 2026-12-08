"""Measure body thickness from the rider's outline in the side-view video.

For each body segment we look across the segment at its middle and measure
how wide the person mask is there. In a side view that is the segment's
front-to-back thickness (limb diameter, chest depth). Several frames are
measured and the median is used.
"""

from __future__ import annotations

import cv2
import numpy as np

SEGMENTS = {  # name -> (joint a, joint b, where along a->b to measure)
    "thigh": ("hip", "knee", 0.5),
    "calf": ("knee", "ankle", 0.35),
    "upper_arm": ("shoulder", "elbow", 0.5),
    "forearm": ("elbow", "wrist", 0.4),
    "chest": ("hip", "shoulder", 0.7),
}


def _mask(frame, model_path):
    from mediapipe import Image, ImageFormat
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode
    opts = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)),
                                 running_mode=RunningMode.IMAGE, num_poses=1, output_segmentation_masks=True)
    with PoseLandmarker.create_from_options(opts) as lm:
        res = lm.detect(Image(image_format=ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
    if not res.segmentation_masks:
        return None
    return np.squeeze(res.segmentation_masks[0].numpy_view()) > 0.5


def _width_across(mask, a, b, t, max_len):
    """Length of the mask run through the point a + t(b-a), perpendicular to a->b."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    n = np.linalg.norm(d)
    if n < 1:
        return np.nan
    perp = np.array([-d[1], d[0]]) / n
    c = a + t * d
    h, w = mask.shape
    def inside(p):
        x, y = int(round(p[0])), int(round(p[1]))
        return 0 <= x < w and 0 <= y < h and mask[y, x]
    if not inside(c):
        return np.nan
    run = 0
    for sgn in (1, -1):
        k = 1
        while k < max_len and inside(c + sgn * k * perp):
            k += 1
        run += k
    return float(run)


def measure(video_path, frame_indices, joints, positions, scale_m_per_px, model_path=None):
    """Thickness in metres for each segment, median over the given analysed positions."""
    from .pose import ensure_model
    from .overlay import read_frame
    model = ensure_model(model_path)
    found = {k: [] for k in SEGMENTS}
    for i in positions:
        frame = read_frame(video_path, int(frame_indices[i]))
        m = _mask(frame, model)
        if m is None:
            continue
        for name, (ja, jb, t) in SEGMENTS.items():
            a, b = joints[ja][i], joints[jb][i]
            seg_len = np.linalg.norm(np.asarray(b) - np.asarray(a))
            wpx = _width_across(m, a, b, t, max_len=int(seg_len))
            if not np.isnan(wpx):
                found[name].append(wpx * scale_m_per_px)
    return {k: float(np.median(v)) for k, v in found.items() if v}


# Expected diameters as a fraction of height (2 x the radii used in cfd.py),
# used to throw away readings where limbs overlap each other or the torso.
EXPECTED = {"thigh": 0.080, "calf": 0.052, "upper_arm": 0.044, "forearm": 0.034, "chest": 0.124}


def body_from_outline(measured: dict, height_m: float) -> tuple[dict, dict]:
    """Turn outline thicknesses into profile-style body measurements (metres).

    Returns (body, rejected): readings far from typical (overlap with another
    body part, or the bike) are dropped and listed in `rejected`.
    """
    body, rejected = {}, {}
    key = {"thigh": "thigh_circ", "calf": "calf_circ", "upper_arm": "upper_arm_circ",
           "forearm": "forearm_circ", "chest": "chest_depth"}
    for seg, d in measured.items():
        exp = EXPECTED[seg] * height_m
        if 0.6 * exp <= d <= 1.4 * exp:
            body[key[seg]] = d if seg == "chest" else np.pi * d
        else:
            rejected[seg] = d
    return body, rejected

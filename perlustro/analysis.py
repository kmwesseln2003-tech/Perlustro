"""Turn tracked joints into fit measurements across the pedal stroke."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .geometry import angle_at, elevation_from_horizontal, fit_circle, tilt_from_vertical
from .pose import PoseTrack

SIDE_JOINTS = ["shoulder", "elbow", "hip", "knee", "ankle"]
MIN_VISIBILITY = 0.5


@dataclass
class StrokeAnalysis:
    side: str                      # body side facing the camera
    forward: int                   # +1 rider faces image-right, -1 image-left
    joints: dict[str, np.ndarray]  # cleaned (N, 2) joint tracks, plus "bottom_bracket" and "pedal"
    crank_radius_px: float
    revolutions: list[tuple[int, int]]  # (start, end) frame positions of each full revolution
    cadence_rpm: float | None
    series: dict[str, np.ndarray]  # per-frame value of each metric
    values: dict[str, float]       # one summary number per metric
    spread: dict[str, float] = field(default_factory=dict)  # std across revolutions
    bdc_frame: int | None = None   # position of a representative bottom-of-stroke frame
    tdc_frame: int | None = None


def pick_side(track: PoseTrack) -> str:
    """The side whose joints the model sees most confidently is the one facing the camera."""
    score = {
        side: float(np.nanmean([np.nanmean(track.visibility[side][j]) for j in SIDE_JOINTS]))
        for side in ("left", "right")
    }
    return max(score, key=score.get)


def _clean(xy: np.ndarray, vis: np.ndarray, smooth: int) -> np.ndarray:
    """Drop low-confidence points, fill short gaps, and lightly smooth."""
    out = xy.copy()
    out[~(vis >= MIN_VISIBILITY)] = np.nan
    n = len(out)
    t = np.arange(n)
    for d in range(2):
        col = out[:, d]
        good = ~np.isnan(col)
        if good.sum() >= 2:
            col[~good] = np.interp(t[~good], t[good], col[good])
        if smooth > 1 and good.sum() >= smooth:
            k = np.ones(smooth) / smooth
            pad = smooth // 2
            padded = np.pad(col, (pad, smooth - 1 - pad), mode="edge")
            col[:] = np.convolve(padded, k, mode="valid")
        out[:, d] = col
    return out


def _revolutions(phase_unwrapped: np.ndarray) -> list[tuple[int, int]]:
    """Split the sequence into full crank revolutions using the unwrapped crank angle."""
    turns = (phase_unwrapped - phase_unwrapped[0]) / (2 * np.pi)
    if turns[-1] < 0:
        turns = -turns
    revs = []
    start = 0
    for k in range(1, int(np.floor(turns[-1])) + 1):
        end = int(np.searchsorted(turns, k))
        if end - start >= 4:
            revs.append((start, end))
        start = end
    return revs


AGGREGATORS = {
    "max_over_stroke": np.nanmax,
    "min_over_stroke": np.nanmin,
    "mean_over_stroke": np.nanmean,
    "range_over_stroke": lambda v: np.nanmax(v) - np.nanmin(v),
}


CALIBRATED = {
    "knee": ["knee_extension_bdc", "knee_flexion_tdc"],
    "hip": ["hip_angle_fitter", "closed_hip_tdc"],
    "elbow": ["elbow_angle"],
    "shoulder": ["shoulder_angle"],
}


def analyse(track: PoseTrack, measures: dict[str, str], side: str | None = None,
            offsets: dict[str, float] | None = None) -> StrokeAnalysis:
    """Compute every metric in `measures` (metric id -> aggregation name).

    `offsets` (joint -> degrees) corrects known pose-model bias, see
    fit_rules/calibration.yaml.
    """
    side = side or pick_side(track)
    smooth = max(1, int(round(track.fps / 15)))
    J = {j: _clean(track.xy[side][j], track.visibility[side][j], smooth) for j in track.xy[side]}

    # Riding direction: shoulders are towards the front of the bike.
    forward = 1 if np.nanmedian(J["shoulder"][:, 0] - J["hip"][:, 0]) > 0 else -1

    # The middle of the foot sits close to the pedal spindle; its path is a circle
    # around the bottom bracket.
    pedal = (J["heel"] + J["foot_index"]) / 2
    bb, radius = fit_circle(pedal)
    J["pedal"] = pedal
    J["bottom_bracket"] = np.tile(bb, (len(pedal), 1))

    rel = pedal - bb
    phase = np.unwrap(np.arctan2(rel[:, 1], rel[:, 0]))
    revs = _revolutions(phase)
    duration_s = len(phase) / track.fps
    cadence = abs(phase[-1] - phase[0]) / (2 * np.pi) / duration_s * 60 if duration_s > 0 else None

    series = {
        "knee_extension_bdc": angle_at(J["hip"], J["knee"], J["ankle"]),
        "knee_flexion_tdc": angle_at(J["hip"], J["knee"], J["ankle"]),
        "hip_angle_fitter": angle_at(J["shoulder"], J["hip"], J["bottom_bracket"]),
        "shoulder_angle": angle_at(J["hip"], J["shoulder"], J["elbow"]),
        "upper_arm_from_vertical": tilt_from_vertical(J["shoulder"], J["elbow"], forward),
        "torso_angle": elevation_from_horizontal(J["hip"], J["shoulder"]),
        "closed_hip_tdc": angle_at(J["shoulder"], J["hip"], J["knee"]),
        "ankle_angle": angle_at(J["knee"], J["ankle"], J["foot_index"]),
        "elbow_angle": angle_at(J["shoulder"], J["elbow"], J["wrist"]),
    }

    for joint, delta in (offsets or {}).items():
        for name in CALIBRATED.get(joint, []):
            if delta:
                series[name] = series[name] + delta

    values, spread = {}, {}
    windows = revs or [(0, len(phase))]
    for metric, how in measures.items():
        if metric not in series:
            continue
        agg = AGGREGATORS[how]
        per_rev = np.array([agg(series[metric][a:b]) for a, b in windows])
        values[metric] = float(np.nanmedian(per_rev))
        spread[metric] = float(np.nanstd(per_rev)) if len(per_rev) > 1 else 0.0

    knee = series["knee_extension_bdc"]
    a, b = windows[len(windows) // 2]
    bdc = a + int(np.nanargmax(knee[a:b]))
    tdc = a + int(np.nanargmin(knee[a:b]))

    return StrokeAnalysis(
        side=side,
        forward=forward,
        joints=J,
        crank_radius_px=radius,
        revolutions=revs,
        cadence_rpm=cadence,
        series=series,
        values=values,
        spread=spread,
        bdc_frame=bdc,
        tdc_frame=tdc,
    )

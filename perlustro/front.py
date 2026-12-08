"""Front-view analysis: knee tracking, hip rocking, shoulder rocking, elbow width."""

from __future__ import annotations

import numpy as np

from .analysis import AGGREGATORS, StrokeAnalysis, _clean


def _line_tilt(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Tilt of the line a-b from horizontal, degrees (image y down)."""
    d = b - a
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    return (ang + 90) % 180 - 90


def _strokes(y: np.ndarray, fps: float) -> list[tuple[int, int]]:
    """Split by the moments one knee is highest (smallest image y)."""
    y = y - np.nanmean(y)
    n = len(y)
    if n < 8:
        return []
    ac = np.correlate(y, y, mode="full")[n - 1:]
    lo, hi = int(fps * 60 / 150), int(fps * 60 / 40)   # 40-150 rpm
    hi = min(hi, n - 1)
    if hi <= lo:
        return []
    period = lo + int(np.argmax(ac[lo:hi]))
    mins = []
    i = 0
    while i < n:
        j = min(n, i + period)
        k = i + int(np.argmin(y[i:j]))
        if not mins or k - mins[-1] >= 0.6 * period:
            mins.append(k)
        i = k + max(1, int(0.6 * period))
    return [(a, b) for a, b in zip(mins, mins[1:]) if b - a >= 4]


def analyse_front(track, measures: dict[str, str]) -> StrokeAnalysis:
    smooth = max(1, int(round(track.fps / 15)))
    L = {j: _clean(track.xy["left"][j], track.visibility["left"][j], smooth) for j in track.xy["left"]}
    R = {j: _clean(track.xy["right"][j], track.visibility["right"][j], smooth) for j in track.xy["right"]}
    hip_w = float(np.nanmedian(np.linalg.norm(L["hip"] - R["hip"], axis=1)))
    mid_x = (L["hip"][:, 0] + R["hip"][:, 0]) / 2

    revs = _strokes(L["knee"][:, 1], track.fps)
    duration = len(mid_x) / track.fps
    cadence = len(revs) / (len(mid_x[revs[0][0]:revs[-1][1]]) / track.fps) * 60 if revs else None

    def pct(v):
        return 100 * v / hip_w

    # Distance of each knee from the body's midline, as % of hip width.
    knee_off_l = pct(np.abs(L["knee"][:, 0] - mid_x))
    knee_off_r = pct(np.abs(R["knee"][:, 0] - mid_x))
    # Knee inside (+) or outside (-) of the ankle, toward the midline.
    kof_l = pct(np.abs(L["ankle"][:, 0] - mid_x) - np.abs(L["knee"][:, 0] - mid_x))
    kof_r = pct(np.abs(R["ankle"][:, 0] - mid_x) - np.abs(R["knee"][:, 0] - mid_x))

    series = {
        "knee_lateral_travel_left": knee_off_l,
        "knee_lateral_travel_right": knee_off_r,
        "knee_inside_foot_left": kof_l,
        "knee_inside_foot_right": kof_r,
        "hip_rock": _line_tilt(R["hip"], L["hip"]),
        "shoulder_rock": _line_tilt(R["shoulder"], L["shoulder"]),
        "elbow_width_ratio": np.linalg.norm(L["elbow"] - R["elbow"], axis=1) / hip_w,
    }
    windows = revs or [(0, len(mid_x))]
    per = {k: np.array([AGGREGATORS[("range_over_stroke" if k.startswith(("knee_lateral", "hip_rock", "shoulder_rock")) else "mean_over_stroke")](v[a:b]) for a, b in windows]) for k, v in series.items()}
    values = {k: float(np.nanmedian(v)) for k, v in per.items()}
    spread = {k: float(np.nanstd(v)) if len(v) > 1 else 0.0 for k, v in per.items()}
    tl, tr = values["knee_lateral_travel_left"], values["knee_lateral_travel_right"]
    values["knee_travel_asymmetry"] = 100 * abs(tl - tr) / max(tl, tr, 1e-6)
    values = {k: v for k, v in values.items() if k in measures}

    joints = {f"{s}_{j}": v for s, src in (("l", L), ("r", R)) for j, v in src.items()}
    a, b = windows[len(windows) // 2]
    top = a + int(np.nanargmin(L["knee"][a:b, 1]))
    bottom = a + int(np.nanargmax(L["knee"][a:b, 1]))
    return StrokeAnalysis(
        side="both", forward=0, joints=joints, crank_radius_px=0.0, revolutions=revs,
        cadence_rpm=cadence, series=series, values=values, spread=spread,
        bdc_frame=bottom, tdc_frame=top,
    )

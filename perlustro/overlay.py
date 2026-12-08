"""Draw the tracked skeleton and key angles on a video frame."""

from __future__ import annotations

import cv2
import numpy as np

from .analysis import StrokeAnalysis

BONES = [("shoulder", "elbow"), ("elbow", "wrist"), ("shoulder", "hip"), ("hip", "knee"),
         ("knee", "ankle"), ("ankle", "heel"), ("heel", "foot_index"), ("ankle", "foot_index")]


def read_frame(video_path: str, frame_index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"could not read frame {frame_index}")
    return frame


def draw(frame: np.ndarray, a: StrokeAnalysis, i: int, labels: dict[str, str]) -> np.ndarray:
    """Draw skeleton for analysed position `i` and angle labels at their joints."""
    img = frame.copy()
    s = max(1, img.shape[1] // 540)
    P = {k: tuple(int(round(c)) for c in v[i]) for k, v in a.joints.items() if not np.isnan(v[i]).any()}
    for p, q in BONES:
        if p in P and q in P:
            cv2.line(img, P[p], P[q], (0, 220, 255), 3 * s, cv2.LINE_AA)
    if "bottom_bracket" in P:
        cv2.circle(img, P["bottom_bracket"], int(a.crank_radius_px), (255, 255, 255), 1 * s, cv2.LINE_AA)
        cv2.circle(img, P["bottom_bracket"], 5 * s, (255, 255, 255), -1, cv2.LINE_AA)
        if "hip" in P:
            cv2.line(img, P["hip"], P["bottom_bracket"], (255, 255, 255), 1 * s, cv2.LINE_AA)
    for k, p in P.items():
        if k != "bottom_bracket":
            cv2.circle(img, p, 5 * s, (0, 80, 255), -1, cv2.LINE_AA)
    for joint, text in labels.items():
        if joint in P:
            x, y = P[joint]
            org = (x + 12 * s, y - 8 * s)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (0, 0, 0), 5 * s, cv2.LINE_AA)
            cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7 * s, (255, 255, 255), 2 * s, cv2.LINE_AA)
    return img


def draw_front(frame: np.ndarray, a: StrokeAnalysis, i: int) -> np.ndarray:
    """Front view: both legs and arms, plus the hip and shoulder lines."""
    img = frame.copy()
    s = max(1, img.shape[1] // 540)
    for prefix, color in (("l_", (0, 220, 255)), ("r_", (255, 160, 0))):
        P = {k[2:]: tuple(int(round(c)) for c in v[i]) for k, v in a.joints.items()
             if k.startswith(prefix) and not np.isnan(v[i]).any()}
        for p, q in BONES:
            if p in P and q in P:
                cv2.line(img, P[p], P[q], color, 3 * s, cv2.LINE_AA)
        for p in P.values():
            cv2.circle(img, p, 5 * s, (0, 80, 255), -1, cv2.LINE_AA)
    for j in ("hip", "shoulder", "elbow"):
        a_, b_ = a.joints.get(f"l_{j}"), a.joints.get(f"r_{j}")
        if a_ is not None and b_ is not None and not (np.isnan(a_[i]).any() or np.isnan(b_[i]).any()):
            cv2.line(img, tuple(int(c) for c in a_[i]), tuple(int(c) for c in b_[i]),
                     (255, 255, 255), 1 * s, cv2.LINE_AA)
    return img

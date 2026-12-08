"""Recording check: is this video good enough to trust the numbers?"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .pose import PoseTrack

KEY_JOINTS = ["shoulder", "elbow", "hip", "knee", "ankle"]


@dataclass
class Check:
    name: str
    ok: bool
    message: str


def _edge_cut(track: PoseTrack, sides, margin=0.02) -> list[str]:
    cut = []
    for side in sides:
        for j in KEY_JOINTS + ["foot_index", "wrist"]:
            xy = track.xy[side][j]
            good = ~np.isnan(xy).any(axis=1)
            if not good.any():
                continue
            x, y = xy[good, 0], xy[good, 1]
            out = ((x < margin * track.width) | (x > (1 - margin) * track.width) |
                   (y < margin * track.height) | (y > (1 - margin) * track.height)).mean()
            if out > 0.1:
                cut.append(j.replace("_", " "))
    return sorted(set(cut))


def check(track: PoseTrack, view: str, side: str | None = None, revolutions: int | None = None,
          camera_angle_deg: float | None = None) -> list[Check]:
    """Return a list of pass/warn checks for `view` ("side", "front" or "diagonal")."""
    out: list[Check] = []

    found = float(np.mean(track.detected)) if track.detected is not None else 1.0
    out.append(Check("Rider found", found >= 0.9,
                     "Rider tracked in every frame." if found >= 0.9 else
                     f"Rider only found in {found:.0%} of frames. Check that you are fully in view and well lit."))

    sides = [side] if (view in ("side", "diagonal") and side) else ["left", "right"]
    vis = float(np.nanmean([np.nanmean(track.visibility[s][j]) for s in sides for j in KEY_JOINTS]))
    out.append(Check("Joints clearly visible", vis >= 0.7,
                     "Joints are clearly visible." if vis >= 0.7 else
                     "Some joints are hard to see. Use better light, fitted clothing, and keep the bike's "
                     "parts from hiding your limbs."))

    cut = _edge_cut(track, sides)
    out.append(Check("Whole rider in frame", not cut,
                     "Whole rider in frame." if not cut else
                     f"Your {', '.join(cut)} go out of frame. Move the camera back or zoom out."))

    if track.brightness is not None and len(track.brightness):
        b = float(np.median(track.brightness))
        ok = 60 <= b <= 205
        out.append(Check("Lighting", ok, "Lighting looks good." if ok else
                         ("Video is dark. Add light in front of you, not behind." if b < 60 else
                          "Video is very bright or washed out. Avoid filming toward a window.")))
    if track.sharpness is not None and len(track.sharpness):
        s = float(np.median(track.sharpness))
        ok = s >= 40
        out.append(Check("Sharpness", ok, "Video is sharp." if ok else
                         "Video looks blurry. Hold focus on the rider (tap-and-hold on iPhone) "
                         "and use more light so the shutter is faster."))

    # Camera angle: in a true side view the left and right shoulders/hips overlap;
    # in a true front view they are well apart.
    sh = np.nanmedian(np.abs(track.xy["left"]["shoulder"][:, 0] - track.xy["right"]["shoulder"][:, 0]))
    hp = np.nanmedian(np.abs(track.xy["left"]["hip"][:, 0] - track.xy["right"]["hip"][:, 0]))
    torso = np.nanmedian(np.linalg.norm(track.xy["left"]["shoulder"] - track.xy["left"]["hip"], axis=1))
    spread = float(max(sh, hp) / torso) if torso > 0 else np.nan
    if view == "diagonal":
        ang = camera_angle_deg if camera_angle_deg is not None else float("nan")
        ok = 25 <= ang <= 65
        out.append(Check("Camera diagonal", ok,
                         f"Camera is {ang:.0f}° round from side-on, good for a diagonal view." if ok else
                         (f"Camera is only {ang:.0f}° from side-on: use Side view, or move it further round "
                          "(about 45°, level with your hip)." if ang < 25 else
                          f"Camera is {ang:.0f}° from side-on, nearly head-on: use Front view, or move it "
                          "back towards the side (about 45°).")))
    elif view == "side":
        ok = spread < 0.25
        out.append(Check("Camera side-on", ok, "Camera is square to the side of the bike." if ok else
                         "Camera looks angled. Put it exactly side-on, level with your hip, "
                         "or switch to Front view if this is a front video."))
    else:
        ok = spread > 0.35
        out.append(Check("Camera head-on", ok, "Camera is square to the front of the bike." if ok else
                         "Camera doesn't look head-on. Put it straight in front of the bike at hip "
                         "height, or switch to Side view if this is a side video."))

    if revolutions is not None:
        ok = revolutions >= 5
        out.append(Check("Enough pedal strokes", ok, f"{revolutions} pedal strokes analysed." if ok else
                         f"Only {revolutions} pedal strokes found. Analyse a longer, steady stretch (15 s or more)."))
    return out

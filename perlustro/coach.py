"""Turn individual scores into a prioritised, coach-style set of recommendations.

Fitters work from the ground up: saddle height first (it moves the hip and
everything above it), then saddle/front-end for the hip angle, then the
cockpit. Only change one thing at a time and re-test.
"""

from __future__ import annotations

from dataclasses import dataclass

from .rules import Score

# (area, metrics that belong to it, why it comes in this order)
PRIORITY = [
    ("Saddle height", ["knee_extension_bdc", "knee_flexion_tdc"],
     "Saddle height sets the leg and moves your hip, so fix it first."),
    ("Hip angle and front-end height", ["hip_angle_fitter", "closed_hip_tdc", "torso_angle"],
     "Once the saddle is right, bar height sets your hip and back, the main comfort-versus-speed trade-off."),
    ("Hip stability", ["hip_rock"],
     "Rocking hips usually point back to saddle height, so check it alongside the side view."),
    ("Knee tracking", ["knee_travel_asymmetry"],
     "Knee tracking is mostly about cleats and feet, adjusted after the saddle."),
    ("Reach", ["shoulder_angle", "upper_arm_from_vertical", "elbow_angle"],
     "Reach (arm pads or stem) is adjusted last, around a settled saddle and hip."),
]


@dataclass
class Recommendation:
    area: str
    why: str
    findings: list[Score]
    action: str | None   # None means this area looks fine


WRONG_VIEW = ("The camera doesn't look square to the bike, so the angles are distorted and no advice is given. "
              "Re-film exactly side-on (or head-on for the front view); see How to film.")

DIAGONAL_INFO = ("Diagonal view: the angles are shown for information only. The legs correct well, but the hip "
                 "and torso still read several degrees off from this camera angle, so no fit advice is given. "
                 "Use a side video for fit advice; this clip's widths feed the CFD model.")

STRAIGHT_ARMS_ROAD = (
    "Your elbows are already nearly straight, so reach isn't short: the closed shoulder angle comes from "
    "sitting fairly upright with your hands low and close. Don't lengthen the stem. Ride the hoods with a "
    "slight elbow bend (about 150–160°), and if that feels cramped, raise the hoods a little or rotate the "
    "bars up slightly before changing stem length.")


def recommend(scores: list[Score], spread: dict[str, float] | None = None,
              mode: str | None = None) -> list[Recommendation]:
    by_key = {s.metric: s for s in scores}
    out = []
    for area, keys, why in PRIORITY:
        found = [by_key[k] for k in keys if k in by_key]
        if not found:
            continue
        off = [s for s in found if s.status in ("too_low", "too_high")]
        edge = [s for s in found if s.status == "acceptable"]
        lead = off[0] if off else (edge[0] if edge else None)
        action = lead.advice.strip() if lead and lead.advice else None
        if area == "Reach" and mode == "road" and lead is not None and lead.metric == "shoulder_angle" \
                and lead.status == "too_low":
            elbow = by_key.get("elbow_angle")
            if elbow is not None and elbow.value == elbow.value and elbow.value >= 160:
                action = STRAIGHT_ARMS_ROAD
        out.append(Recommendation(area, why, found, action))
    return out


def headline(recs: list[Recommendation]) -> str:
    """One sentence a coach would open with."""
    todo = [r for r in recs if r.action and any(s.status in ("too_low", "too_high") for s in r.findings)]
    if not todo:
        near = [r for r in recs if r.action]
        if near:
            return f"Your position is within range. Small refinement possible: {near[0].area.lower()}."
        return "Your position is within the target ranges. Nice work."
    first = todo[0]
    return f"Start with {first.area.lower()}: {first.action} Change one thing at a time and re-film."


def consistency_note(spread: dict[str, float]) -> str | None:
    knee = spread.get("knee_extension_bdc", 0.0)
    if knee > 3.0:
        return (f"Your bottom-of-stroke knee angle varies by about {knee:.0f}° from stroke to "
                "stroke, which can mean hip rocking or a fading effort. Re-film steady, at race effort.")
    return None

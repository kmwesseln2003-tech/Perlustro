"""One full analysis: track, measure, score, coach, save. Used by the app and the CLI."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2

from . import aero, analysis, coach, front, overlay, pose, quality, rules
from .profile import Profile

SNAPSHOTS = {
    "bottom_of_stroke": ("bdc_frame", {"knee": "knee_extension_bdc", "hip": "hip_angle_fitter",
                                        "shoulder": "shoulder_angle", "elbow": "elbow_angle"}),
    "top_of_stroke": ("tdc_frame", {"knee": "knee_flexion_tdc", "hip": "closed_hip_tdc"}),
}
SHORT = {"knee_extension_bdc": "knee", "knee_flexion_tdc": "knee", "hip_angle_fitter": "hip",
         "closed_hip_tdc": "hip-closed", "shoulder_angle": "shoulder", "elbow_angle": "elbow"}


@dataclass
class RunResult:
    mode: str
    view: str
    checks: list
    out_dir: Path
    analysis: analysis.StrokeAnalysis
    scores: list[rules.Score]
    recommendations: list[coach.Recommendation]
    headline: str
    consistency: str | None
    times_s: list[float]
    snapshots: dict[str, Path]
    aero: aero.AeroEstimate | None = None
    video: Path | None = None
    frame_indices: list | None = None


def run(video, *, mode="triathlon", view="side", start_s=0.0, duration_s=20.0, side=None, rules_path=None,
        model_path=None, out_root="output", progress=None, profile: Profile | None = None,
        accurate: bool = False) -> RunResult:
    video = Path(video)
    fit_rules = rules.load_rules(rules_path, "front" if view == "front" else mode)
    track = pose.track_video(video, model_path=model_path, start_s=start_s,
                             duration_s=duration_s, progress=progress, segmentation=(view == "front"))
    pose_model = "mediapipe"
    if accurate:
        from . import pose_vitpose
        pose_vitpose.refine(video, track, progress=progress)
        pose_model = "vitpose"
    if view == "front":
        a = front.analyse_front(track, rules.measures(fit_rules))
    else:
        a = analysis.analyse(track, rules.measures(fit_rules), side=side,
                             offsets=rules.load_offsets(model=pose_model))
    est = _aero(track, a, view, mode, profile or Profile())
    checks = quality.check(track, view, a.side if view == "side" else None, len(a.revolutions))
    values = dict(a.values)
    hidden = []
    if view == "front" and mode == "triathlon":
        # In the aero position the forearms, bars and head hide the hips and
        # shoulders from a head-on camera, so those points are guesses.
        for k in ("hip_rock", "shoulder_rock"):
            if k in values:
                values[k] = float("nan")
                hidden.append(k)
    scores = rules.score(fit_rules, values)
    recs = coach.recommend(scores, mode=mode)
    wrong_view = any(not c.ok and c.name.startswith("Camera") for c in checks)

    out = Path(out_root) / f"{time.strftime('%Y-%m-%d_%H%M%S')}_{video.stem}"
    out.mkdir(parents=True, exist_ok=True)
    snaps = {}
    for name, (attr, labels) in SNAPSHOTS.items():
        i = getattr(a, attr)
        frame = overlay.read_frame(video, int(track.frame_indices[i]))
        snaps[name] = out / f"{name}.jpg"
        if view == "front":
            img = overlay.draw_front(frame, a, i)
        else:
            text = {joint: f"{SHORT[m]} {a.series[m][i]:.0f}" for joint, m in labels.items()}
            img = overlay.draw(frame, a, i, text)
        cv2.imwrite(str(snaps[name]), img)

    result = RunResult(
        mode=mode, view=view, checks=checks, out_dir=out, analysis=a, scores=scores, recommendations=recs,
        headline=(coach.WRONG_VIEW if wrong_view else coach.headline(recs)),
        consistency=coach.consistency_note(a.spread),
        times_s=(track.frame_indices / track.source_fps).tolist(),
        snapshots=snaps,
        aero=est,
        video=video,
        frame_indices=list(map(int, track.frame_indices)),
    )
    report = {
        "video": str(video), "mode": mode, "view": view, "pose_model": pose_model,
        "checks": [asdict(c) for c in checks], "start_s": start_s, "duration_s": duration_s,
        "created": time.strftime("%Y-%m-%d %H:%M"),
        "side": a.side, "revolutions": len(a.revolutions), "cadence_rpm": a.cadence_rpm,
        "headline": result.headline,
        "recommendations": ([] if wrong_view else
                            [{"area": r.area, "why": r.why, "action": r.action} for r in recs]),
        "view_ok": not wrong_view, "hidden_in_view": hidden,
        "metrics": [{**asdict(s), "spread": a.spread.get(s.metric)} for s in scores],
        "aero": ({**asdict(est), "cda_mid": est.cda_mid} if est else None),
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return result


def _aero(track, a, view, mode, prof: Profile):
    """Aero estimate if the profile has what it needs, else None."""
    import numpy as np
    try:
        if view == "side":
            if not prof.weight_kg:
                return None
            torso = float(np.nanmedian(a.series["torso_angle"]))
            seat = aero.effective_seat_angle(a.joints["hip"], a.joints["bottom_bracket"][0])
            return aero.from_side(torso, seat, prof.weight_kg)
        ref_cm = prof.pad_width_cm if mode == "triathlon" else prof.hood_width_cm
        if not ref_cm or track.mask_area is None:
            return None
        joint = "elbow" if mode == "triathlon" else "wrist"
        ref_px = float(np.nanmedian(np.linalg.norm(a.joints[f"l_{joint}"] - a.joints[f"r_{joint}"], axis=1)))
        return aero.from_front(float(np.nanmedian(track.mask_area)), ref_px, ref_cm / 100)
    except (KeyError, ValueError):
        return None


def history(out_root="output") -> list[dict]:
    """All saved reports, newest first."""
    reports = []
    for p in sorted(Path(out_root).glob("*/report.json"), reverse=True):
        try:
            d = json.loads(p.read_text())
            d["folder"] = str(p.parent)
            reports.append(d)
        except (OSError, json.JSONDecodeError):
            continue
    return reports

"""Command line: python -m perlustro path/to/video.mov"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2

from . import analysis, overlay, pose, rules

STATUS_TEXT = {
    "in_target": "on target",
    "acceptable": "OK, near the edge",
    "too_low": "TOO LOW",
    "too_high": "TOO HIGH",
    "info": "for info",
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Analyse a side-view trainer video for triathlon fit.")
    p.add_argument("video")
    p.add_argument("--start", type=float, default=0.0, help="seconds into the video to start")
    p.add_argument("--duration", type=float, default=20.0, help="seconds to analyse (0 = all)")
    p.add_argument("--side", choices=["left", "right"], help="force the body side facing the camera")
    p.add_argument("--rules", help="fit rules YAML (default: triathlon aero)")
    p.add_argument("--model", help="pose model .task file (default: download once)")
    p.add_argument("--out", default="output", help="folder for the report and snapshots")
    args = p.parse_args(argv)

    fit_rules = rules.load_rules(args.rules)
    print(f"Tracking joints in {args.video} ...")
    track = pose.track_video(
        args.video, model_path=args.model, start_s=args.start,
        duration_s=args.duration or None,
    )
    a = analysis.analyse(track, rules.measures(fit_rules), side=args.side)
    scores = rules.score(fit_rules, a.values)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print()
    print(f"Side facing camera: {a.side}.  Revolutions analysed: {len(a.revolutions)}."
          + (f"  Cadence: {a.cadence_rpm:.0f} rpm." if a.cadence_rpm else ""))
    print()
    for s in scores:
        rng = f"  (target {s.target[0]:g}-{s.target[1]:g})" if s.target else ""
        sd = a.spread.get(s.metric, 0)
        print(f"  {s.label:<40} {s.value:6.1f}° ±{sd:.1f}  {STATUS_TEXT[s.status]}{rng}")
        if s.advice:
            print(f"      -> {s.advice.strip()}")

    for name, i, labels in [
        ("bottom_of_stroke", a.bdc_frame, {"knee": "knee {:.0f}", "hip": "hip {:.0f}", "shoulder": "shoulder {:.0f}"}),
        ("top_of_stroke", a.tdc_frame, {"knee": "knee {:.0f}", "hip": "hip-closed {:.0f}"}),
    ]:
        key = {"knee": "knee_extension_bdc", "hip": "hip_angle_fitter", "shoulder": "shoulder_angle"}
        if name == "top_of_stroke":
            key = {"knee": "knee_flexion_tdc", "hip": "closed_hip_tdc"}
        text = {j: fmt.format(a.series[key[j]][i]) for j, fmt in labels.items()}
        frame = overlay.read_frame(args.video, int(track.frame_indices[i]))
        cv2.imwrite(str(out / f"{name}.jpg"), overlay.draw(frame, a, i, text))

    report = {
        "video": str(args.video),
        "side": a.side,
        "revolutions": len(a.revolutions),
        "cadence_rpm": a.cadence_rpm,
        "metrics": [
            {**s.__dict__, "spread": a.spread.get(s.metric)} for s in scores
        ],
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    print(f"\nSaved report and snapshots to {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Command line: python -m perlustro path/to/video.mov"""

from __future__ import annotations

import argparse
import sys

from .run import run

STATUS_TEXT = {
    "in_target": "on target",
    "acceptable": "OK, near the edge",
    "too_low": "TOO LOW",
    "too_high": "TOO HIGH",
    "info": "for info",
    "unavailable": "could not measure",
}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description="Analyse a side-view trainer video for triathlon fit.")
    p.add_argument("video")
    p.add_argument("--mode", choices=["triathlon", "road"], default="triathlon",
                   help="position to judge: triathlon aero or road on the hoods")
    p.add_argument("--view", choices=["side", "front", "diagonal"], default="side", help="camera position")
    p.add_argument("--accurate", action="store_true", help="use ViTPose+ for the main joints (slower)")
    p.add_argument("--start", type=float, default=0.0, help="seconds into the video to start")
    p.add_argument("--duration", type=float, default=20.0, help="seconds to analyse (0 = all)")
    p.add_argument("--side", choices=["left", "right"], help="force the body side facing the camera")
    p.add_argument("--rules", help="fit rules YAML (default: triathlon aero)")
    p.add_argument("--model", help="pose model .task file (default: download once)")
    p.add_argument("--out", default="output", help="folder for reports and snapshots")
    args = p.parse_args(argv)

    if args.view == "diagonal" and not args.accurate:
        print("Tip: diagonal views need --accurate (ViTPose+); the standard model misplaces the feet and shoulders "
              "from this angle.")
    print(f"Tracking joints in {args.video} ...")
    r = run(args.video, mode=args.mode, view=args.view, accurate=args.accurate, start_s=args.start, duration_s=args.duration or None, side=args.side,
            rules_path=args.rules, model_path=args.model, out_root=args.out)
    a = r.analysis
    print(f"\nSide facing camera: {a.side}.  Revolutions analysed: {len(a.revolutions)}."
          + (f"  Cadence: {a.cadence_rpm:.0f} rpm." if a.cadence_rpm else ""))
    print("\nRecording check:")
    for c in r.checks:
        print(f"  {'OK  ' if c.ok else 'WARN'} {c.message}")
    print(f"\nCoach: {r.headline}\n")
    for s in r.scores:
        rng = (f"  (target {s.target[0]:g}-{s.target[1]:g}, OK {s.acceptable[0]:g}-{s.acceptable[1]:g})"
               if s.target else "")
        sp = a.spread.get(s.metric)
        pm = f" ±{sp:.1f}" if sp else "     "
        print(f"  {s.label:<48} {s.value:6.1f}{s.unit}{pm}  "
              f"{STATUS_TEXT[s.status]}{rng}")
    if r.widths_m:
        print(f"\nDiagonal view at {r.camera_angle_deg:.0f}° from side-on. Widths, centre to centre:")
        for k, v in r.widths_m.items():
            print(f"  {k:<12} {v * 100:5.1f} cm  ({v / 0.0254:4.1f} in)")
    if r.consistency:
        print(f"\nNote: {r.consistency}")
    print(f"\nSaved report and snapshots to {r.out_dir}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())

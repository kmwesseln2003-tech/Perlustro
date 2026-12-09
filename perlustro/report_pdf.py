"""One-page fit-and-aero report as a PDF (matplotlib only).

    python -m perlustro.report_pdf output/<analysis folder> [--sweep output/sweeps/<sweep>]
"""

from __future__ import annotations

import argparse
import json
import sys
import textwrap
from pathlib import Path

from .cfd_results import MPH, hms, power_parts, speed_for

STATUS = {"in_target": ("on target", "#2a9d5c"), "acceptable": ("OK", "#d4a017"),
          "too_low": ("too low", "#c0392b"), "too_high": ("too high", "#c0392b"),
          "info": ("info", "#777"), "unavailable": ("n/a", "#777")}


def _latest_cfd(report_dir: Path):
    hits = sorted(report_dir.glob("cfd/crank_*/openfoam_case/results/summary.json"))
    return json.loads(hits[0].read_text()) if hits else None


VIEW_USE = {"side": "fit angles", "front": "knee tracking", "diagonal": "body widths"}


def build(report_dir, profile=None, sweep_dir: Path | None = None, out_path: Path | None = None) -> Path:
    """report_dir: one analysis folder, or a list of folders (several views of the
    same position: side for fit angles, front for knee tracking, diagonal for widths)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from . import profile as profile_mod

    dirs = [Path(d) for d in (report_dir if isinstance(report_dir, (list, tuple)) else [report_dir])]
    reps = [json.loads((d / "report.json").read_text()) for d in dirs]
    usable = [i for i, r in enumerate(reps) if r.get("view_ok", True)]
    main = next((i for i in usable if reps[i].get("view", "side") == "side"), usable[0] if usable else 0)
    report_dir, rep = dirs[main], reps[main]
    multi = len(dirs) > 1
    prof = profile or profile_mod.load(report_dir.parent / "profile.json")
    ride = prof.ride()
    mass = (prof.weight_kg or 75) + 9
    cfd = next((c for c in (_latest_cfd(d) for d in dirs) if c), None)
    sweep = None
    if sweep_dir and (Path(sweep_dir) / "sweep_summary.json").exists():
        sweep = json.loads((Path(sweep_dir) / "sweep_summary.json").read_text())

    # Which CdA to quote: field test > CFD (sweep baseline / case) > side-view estimate
    if prof.field_cda:
        cda, src = prof.field_cda, "field test"
    elif sweep and sweep.get("crank_mean_cda"):
        cda, src = sweep["crank_mean_cda"], "CFD, averaged over the pedal stroke"
    elif sweep:
        cda, src = sweep["baseline_cda"], "CFD"
    elif cfd:
        cda, src = cfd["cda"], "CFD"
    elif rep.get("aero"):
        cda, src = rep["aero"]["cda_mid"], "side-view estimate"
    else:
        cda, src = None, None

    fig = plt.figure(figsize=(8.5, 11))
    fig.text(0.05, 0.965, "Perlustro fit and aero report", fontsize=18, weight="bold")
    if multi:
        sub_ = (f"{rep.get('created', '')}   ·   {rep['mode']} position   ·   " + "   ·   ".join(
            f"{r.get('view', 'side').title()}: {Path(r['video']).name}" for r in reps))
    else:
        sub_ = (f"{rep.get('created', '')}   ·   {rep['mode']} position   ·   {Path(rep['video']).name}   ·   "
                f"{rep.get('revolutions', 0)} pedal strokes"
                + (f" at {rep['cadence_rpm']:.0f} rpm" if rep.get("cadence_rpm") else ""))
    fig.text(0.05, 0.945, sub_, fontsize=8 if multi else 9, color="#555")

    # snapshots: bottom and top of the stroke, or one per view
    if multi:
        shots = [(d / "bottom_of_stroke.jpg", f"{r.get('view', 'side').title()} view ({VIEW_USE.get(r.get('view', 'side'), '')})")
                 for d, r in zip(dirs, reps)][:3]
        w = 0.9 / len(shots)
        pos = [(0.05 + k * w, w - 0.01) for k in range(len(shots))]
    else:
        shots = [(report_dir / "bottom_of_stroke.jpg", "Bottom of stroke"), (report_dir / "top_of_stroke.jpg", "Top of stroke")]
        pos = [(0.05, 0.43), (0.52, 0.43)]
    for (f, title), (x, wd) in zip(shots, pos):
        if f.exists():
            ax = fig.add_axes([x, 0.69, wd, 0.22])
            ax.imshow(mpimg.imread(str(f)))
            ax.set_title(title, fontsize=9)
            ax.axis("off")

    # fit table
    rows = [m for m in rep["metrics"] if m.get("status") != "unavailable"]
    if multi:   # add the front view's knee tracking and hip rock
        for r in reps:
            if r.get("view") == "front" and r.get("view_ok", True):
                rows = [m for m in rows if m.get("status") != "info"][:7] + [
                    {**m, "label": m["label"] + " (front)"} for m in r["metrics"]
                    if m.get("status") not in ("unavailable", "info")]
    ax = fig.add_axes([0.05, 0.475, 0.9, 0.205])
    ax.axis("off")
    ax.text(0, 1.0, "Fit", fontsize=13, weight="bold", va="top")
    y = 0.88
    for m in rows[:11]:
        lbl, col = STATUS.get(m["status"], ("", "#777"))
        u = m.get("unit", "°")
        tgt = f"target {m['target'][0]:g}–{m['target'][1]:g}{u}" if m.get("target") else ""
        ax.text(0.0, y, m["label"], fontsize=9, va="top")
        ax.text(0.52, y, f"{m['value']:.0f}{u}", fontsize=9, va="top", weight="bold")
        ax.text(0.62, y, tgt, fontsize=8, va="top", color="#555")
        ax.text(0.86, y, lbl, fontsize=9, va="top", color=col, weight="bold")
        y -= 0.095

    # coach
    ax = fig.add_axes([0.05, 0.345, 0.9, 0.125])
    ax.axis("off")
    ax.text(0, 1.0, "What to change, in order", fontsize=13, weight="bold", va="top")
    y = 0.8
    from .coach import PRIORITY
    order = {area: k for k, (area, _, _) in enumerate(PRIORITY)}
    pool = [(order.get(x["area"], 99), x) for i in usable for x in reps[i].get("recommendations", [])
            if x.get("action") and reps[i].get("view", "side") in ("side", "front")]
    pool.sort(key=lambda t: t[0])
    recs, seen = [], set()
    for _, x in pool:
        if x["area"] not in seen:
            seen.add(x["area"])
            recs.append(x)
    recs = recs[:3] or [{"area": "Overall", "action": rep.get("headline", "")}]
    for n, r in enumerate(recs, 1):
        txt = textwrap.fill(f"{n}. {r['area']}: {r['action']}", 110)
        ax.text(0, y, txt, fontsize=8.5, va="top")
        y -= 0.15 * (txt.count("\n") + 1) + 0.05

    # aero
    ax = fig.add_axes([0.05, 0.04, 0.9, 0.30])
    ax.axis("off")
    ax.text(0, 1.0, "Aero", fontsize=13, weight="bold", va="top")
    if cda is None:
        ax.text(0, 0.85, "Add your weight in Rider profile (or run CFD / a field test) for aero numbers.",
                fontsize=9, va="top")
    else:
        ax.text(0, 0.88, f"CdA {cda:.3f} m² ({src}). {mass:.0f} kg rider + bike, Crr {ride['crr']}, "
                f"air {ride['rho']:.3f} kg/m³, 2.5% drivetrain loss.", fontsize=9, va="top")
        v40 = 40 / 3.6
        p40 = power_parts(v40, cda, mass, ride["rho"], ride["crr"])
        drag = 0.5 * ride["rho"] * cda * v40**2
        ax.text(0, 0.79, f"At 40 km/h (24.9 mph): drag {drag:.1f} N ({drag * 0.2248:.1f} lbf), "
                f"{p40['aero_W']:.0f} W to push the air + {p40['rolling_W']:.0f} W tyres + "
                f"{p40['drivetrain_W']:.0f} W drivetrain = {p40['total_W']:.0f} W at the pedals.",
                fontsize=9, va="top", weight="bold")
        y = 0.68
        ax.text(0, y, "Pedal power to hold (air drag part)", fontsize=9, weight="bold", va="top")
        ax.text(0.5, y, "Speed and time at", fontsize=9, weight="bold", va="top")
        for k, kmh in enumerate((30, 35, 40, 45)):
            pp = power_parts(kmh / 3.6, cda, mass, ride["rho"], ride["crr"])
            ax.text(0, y - 0.085 * (k + 1), f"{kmh} km/h ({kmh * MPH:.1f} mph): {pp['total_W']:.0f} W "
                    f"({pp['aero_W']:.0f} W)", fontsize=9, va="top")
        for k, P in enumerate((150, 200, 250, 300)):
            v = speed_for(P, cda, mass, ride["rho"], ride["crr"])
            ax.text(0.5, y - 0.085 * (k + 1), f"{P} W: {v * 3.6:.1f} km/h ({v * 3.6 * MPH:.1f} mph), "
                    f"40 km {hms(40000 / v)}, 112 mi {hms(180000 / v)}", fontsize=9, va="top")
        widths = next((r.get("widths_m") for r in reps if r.get("widths_m")), None)
        if widths:
            ax.text(0, 0.25, "Body widths from the diagonal view (centre to centre): " + ", ".join(
                f"{k.replace('_', ' ')} {v * 100:.0f} cm" for k, v in widths.items()
                if k in ("shoulder", "elbow", "hip", "knee")), fontsize=8.5, va="top")
        if sweep and sweep.get("position"):
            y = 0.17
            ax.text(0, y, "Position changes tested in CFD (watts saved at 25 mph, time over 112 mi at 250 W)",
                    fontsize=9, weight="bold", va="top")
            for k, r in enumerate(sweep["position"][:4]):
                ax.text(0, y - 0.055 * (k + 1), f"{r['label']}: {r['w_saved_25mph']:+.1f} W, "
                        f"{r['s_saved_180k'] / 60:+.1f} min", fontsize=9, va="top")
        if src != "field test":
            fig.text(0.05, 0.015, "Model numbers: a field test (Measure real CdA tab) makes these your real watts.",
                    fontsize=7.5, color="#777", va="top")

    out_path = Path(out_path or report_dir / ("perlustro_report_combined.pdf" if multi else "perlustro_report.pdf"))
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report_dir", nargs="+", help="one analysis folder, or several views of the same position")
    p.add_argument("--sweep")
    args = p.parse_args(argv)
    dirs = [Path(d) for d in args.report_dir]
    print(build(dirs if len(dirs) > 1 else dirs[0], sweep_dir=Path(args.sweep) if args.sweep else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())

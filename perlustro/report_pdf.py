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


def build(report_dir: Path, profile=None, sweep_dir: Path | None = None, out_path: Path | None = None) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt
    from . import profile as profile_mod

    report_dir = Path(report_dir)
    rep = json.loads((report_dir / "report.json").read_text())
    prof = profile or profile_mod.load(report_dir.parent / "profile.json")
    ride = prof.ride()
    mass = (prof.weight_kg or 75) + 9
    cfd = _latest_cfd(report_dir)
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
    fig.text(0.05, 0.945, f"{rep.get('created', '')}   ·   {rep['mode']} position   ·   "
             f"{Path(rep['video']).name}   ·   {rep.get('revolutions', 0)} pedal strokes"
             + (f" at {rep['cadence_rpm']:.0f} rpm" if rep.get("cadence_rpm") else ""), fontsize=9, color="#555")

    # snapshots
    for k, (name, x) in enumerate((("bottom_of_stroke", 0.05), ("top_of_stroke", 0.52))):
        f = report_dir / f"{name}.jpg"
        if f.exists():
            ax = fig.add_axes([x, 0.69, 0.43, 0.22])
            ax.imshow(mpimg.imread(str(f))[:, :, ::-1] if f.suffix == ".npy" else mpimg.imread(str(f)))
            ax.set_title(name.replace("_", " ").capitalize(), fontsize=9)
            ax.axis("off")

    # fit table
    rows = [m for m in rep["metrics"] if m.get("status") != "unavailable"]
    ax = fig.add_axes([0.05, 0.43, 0.9, 0.25])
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
        y -= 0.08

    # coach
    ax = fig.add_axes([0.05, 0.29, 0.9, 0.14])
    ax.axis("off")
    ax.text(0, 1.0, "What to change, in order", fontsize=13, weight="bold", va="top")
    y = 0.8
    recs = [r for r in rep.get("recommendations", []) if r.get("action")][:3] or \
        [{"area": "Overall", "action": rep.get("headline", "")}]
    for n, r in enumerate(recs, 1):
        txt = textwrap.fill(f"{n}. {r['area']}: {r['action']}", 110)
        ax.text(0, y, txt, fontsize=8.5, va="top")
        y -= 0.13 * (txt.count("\n") + 1) + 0.05

    # aero
    ax = fig.add_axes([0.05, 0.05, 0.9, 0.23])
    ax.axis("off")
    ax.text(0, 1.0, "Aero", fontsize=13, weight="bold", va="top")
    if cda is None:
        ax.text(0, 0.85, "Add your weight in Rider profile (or run CFD / a field test) for aero numbers.",
                fontsize=9, va="top")
    else:
        ax.text(0, 0.88, f"CdA {cda:.3f} m² ({src}). {mass:.0f} kg rider + bike, Crr {ride['crr']}, "
                f"air {ride['rho']:.3f} kg/m³, 2.5% drivetrain loss.", fontsize=9, va="top")
        y = 0.76
        ax.text(0, y, "Pedal power to hold", fontsize=9, weight="bold", va="top")
        ax.text(0.5, y, "Speed and time at", fontsize=9, weight="bold", va="top")
        for k, mph in enumerate((20, 22, 25)):
            w = power_parts(mph / MPH / 3.6, cda, mass, ride["rho"], ride["crr"])["total_W"]
            ax.text(0, y - 0.1 * (k + 1), f"{mph} mph ({mph / MPH:.1f} km/h): {w:.0f} W", fontsize=9, va="top")
        for k, P in enumerate((200, 250, 300)):
            v = speed_for(P, cda, mass, ride["rho"], ride["crr"])
            ax.text(0.5, y - 0.1 * (k + 1), f"{P} W: {v * 3.6 * MPH:.1f} mph ({v * 3.6:.1f} km/h), "
                    f"40 km {hms(40000 / v)}, 112 mi {hms(180000 / v)}", fontsize=9, va="top")
        if sweep and sweep.get("position"):
            y = 0.33
            ax.text(0, y, "Position changes tested in CFD (watts saved at 25 mph, time over 112 mi at 250 W)",
                    fontsize=9, weight="bold", va="top")
            for k, r in enumerate(sweep["position"][:4]):
                ax.text(0, y - 0.09 * (k + 1), f"{r['label']}: {r['w_saved_25mph']:+.1f} W, "
                        f"{r['s_saved_180k'] / 60:+.1f} min", fontsize=9, va="top")
        if src != "field test":
            ax.text(0, -0.05, "Model numbers: a field test (Measure real CdA tab) makes these your real watts.",
                    fontsize=7.5, color="#777", va="top")

    out_path = Path(out_path or report_dir / "perlustro_report.pdf")
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("report_dir")
    p.add_argument("--sweep")
    args = p.parse_args(argv)
    print(build(Path(args.report_dir), sweep_dir=Path(args.sweep) if args.sweep else None))
    return 0


if __name__ == "__main__":
    sys.exit(main())

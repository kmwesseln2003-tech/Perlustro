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
        cda, src = rep["aero"]["cda_mid"], "rough estimate from the video; CFD or a field test is more accurate"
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
            ax = fig.add_axes([x, 0.70, wd, 0.21])
            ax.imshow(mpimg.imread(str(f)))
            ax.set_title(title, fontsize=9)
            ax.axis("off")

    # Everything below the pictures flows top to bottom, so sections never overlap.
    # If it doesn't fit on the page, everything is redrawn a little smaller.
    from .coach import PRIORITY
    rows = [m for m in rep["metrics"] if m.get("status") != "unavailable"]
    if multi:   # add the front view's knee tracking and hip rock
        for r in reps:
            if r.get("view") == "front" and r.get("view_ok", True):
                rows = [m for m in rows if m.get("status") != "info"][:7] + [
                    {**m, "label": m["label"] + " (front)"} for m in r["metrics"]
                    if m.get("status") not in ("unavailable", "info")]
    rows = rows[:11]
    order = {area: k for k, (area, _, _) in enumerate(PRIORITY)}
    knee_ok = any(m.get("metric") == "knee_extension_bdc" and m.get("status") in ("in_target", "acceptable")
                  for m in rep["metrics"])
    pool = [(order.get(x["area"], 99), x) for i in usable for x in reps[i].get("recommendations", [])
            if x.get("action") and reps[i].get("view", "side") in ("side", "front")
            # hip rock from the front points at saddle height; trust the side view's knee angle over it
            and not (multi and knee_ok and x["area"] == "Hip stability")]
    pool.sort(key=lambda t: t[0])
    recs, seen = [], set()
    for _, x in pool:
        if x["area"] not in seen:
            seen.add(x["area"])
            recs.append(x)
    recs = recs[:3] or [{"area": "Overall", "action": rep.get("headline", "")}]
    widths = next((r.get("widths_m") for r in reps if r.get("widths_m")), None)

    def draw(scale: float) -> float:
        texts = []
        y = [0.672]

        def put(x, txt, size, adv=True, **kw):
            texts.append(fig.text(x, y[0], txt, fontsize=size * scale, va="top", **kw))
            if adv:
                y[0] -= (txt.count("\n") + 1) * size * scale * 1.42 / 72 / 11

        def gap(pt):
            y[0] -= pt * scale / 72 / 11

        def wrap(txt, size):
            return textwrap.fill(txt, int(115 * 9 / (size * scale)))

        put(0.05, "Fit", 13, weight="bold")
        gap(2)
        for m in rows:
            lbl, col = STATUS.get(m["status"], ("", "#777"))
            u = m.get("unit", "°")
            tgt = f"target {m['target'][0]:g}–{m['target'][1]:g}{u}" if m.get("target") else ""
            put(0.05, m["label"], 9, adv=False)
            put(0.52, f"{m['value']:.0f}{u}", 9, adv=False, weight="bold")
            put(0.61, tgt, 8, adv=False, color="#555")
            put(0.85, lbl, 9, weight="bold", color=col)
        gap(10)
        put(0.05, "What to change, in order", 13, weight="bold")
        gap(2)
        for n, r in enumerate(recs, 1):
            put(0.05, wrap(f"{n}. {r['area']}: {r['action']}", 8.5), 8.5)
            gap(4)
        gap(8)
        put(0.05, "Aero", 13, weight="bold")
        gap(2)
        if cda is None:
            put(0.05, "Add your weight in Rider profile (or run CFD / a field test) for aero numbers.", 9)
        else:
            put(0.05, wrap(f"CdA {cda:.3f} m² ({src}). {mass:.0f} kg rider + bike, Crr {ride['crr']}, "
                           f"air {ride['rho']:.3f} kg/m³, 2.5% drivetrain loss.", 9), 9)
            v40 = 40 / 3.6
            p40 = power_parts(v40, cda, mass, ride["rho"], ride["crr"])
            drag = 0.5 * ride["rho"] * cda * v40**2
            gap(3)
            put(0.05, wrap(f"At 40 km/h (24.9 mph): drag {drag:.1f} N ({drag * 0.2248:.1f} lbf). "
                           f"{p40['aero_W']:.0f} W to push the air + {p40['rolling_W']:.0f} W tyres + "
                           f"{p40['drivetrain_W']:.0f} W drivetrain = {p40['total_W']:.0f} W at the pedals.", 9.5),
                9.5, weight="bold")
            gap(5)
            put(0.05, "Pedal power to hold (air part)", 9, adv=False, weight="bold")
            put(0.52, "Speed and time at", 9, weight="bold")
            for kmh, P in zip((30, 35, 40, 45), (150, 200, 250, 300)):
                pp = power_parts(kmh / 3.6, cda, mass, ride["rho"], ride["crr"])
                v = speed_for(P, cda, mass, ride["rho"], ride["crr"])
                put(0.05, f"{kmh} km/h ({kmh * MPH:.1f} mph): {pp['total_W']:.0f} W ({pp['aero_W']:.0f} W)", 9,
                    adv=False)
                put(0.52, f"{P} W: {v * 3.6:.1f} km/h ({v * 3.6 * MPH:.1f} mph), 40 km {hms(40000 / v)}, "
                    f"112 mi {hms(180000 / v)}", 9)
            if widths:
                gap(5)
                put(0.05, wrap("Body widths from the diagonal view (centre to centre): " + ", ".join(
                    f"{k.replace('_', ' ')} {v * 100:.0f} cm" for k, v in widths.items()
                    if k in ("shoulder", "elbow", "hip", "knee")), 8.5), 8.5)
            if sweep and sweep.get("position"):
                gap(5)
                put(0.05, "Position changes tested in CFD (watts saved at 25 mph, time over 112 mi at 250 W)", 9,
                    weight="bold")
                for r in sweep["position"][:4]:
                    put(0.05, f"{r['label']}: {r['w_saved_25mph']:+.1f} W, {r['s_saved_180k'] / 60:+.1f} min", 9)
            if src != "field test":
                gap(4)
                put(0.05, "Model numbers: a field test (Measure real CdA tab) makes these your real watts.", 7.5,
                    color="#777")
        return y[0], texts

    scale = 1.0
    for _ in range(5):
        bottom, texts = draw(scale)
        if bottom >= 0.02:
            break
        for t in texts:
            t.remove()
        scale *= 0.9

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

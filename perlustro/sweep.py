"""CFD studies from one video: position changes, crank angles, mesh check, crosswind.

    python -m perlustro.sweep VIDEO --start 5 --duration 10 --cores 8

builds output/sweeps/<video>_<time>/ with one OpenFOAM case per run and a
run_all.sh that runs them one after another (skipping finished ones, so it
can be restarted) and then writes sweep_summary.md and charts.

Studies:
  position  pads 10 and 20 mm lower, elbows 3 cm narrower, head 3 cm lower
  crank     cranks at 45, 90 and 135 deg as well as 0 (average over the stroke)
  mesh      coarse and fine mesh as well as medium (how much to trust the numbers)
  yaw       5 and 10 deg crosswind
"""

from __future__ import annotations

import argparse
import json
import stat
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

UPPER = ("shoulder", "elbow", "wrist")


def pads_down(mm: float):
    """Lower the front end: tip the upper body forward about the hips until
    the elbows (arm pads) sit `mm` lower."""
    def adjust(p):
        J = dict(p.joints)
        hip = (J["near_hip"] + J["far_hip"]) / 2
        elbow = (J["near_elbow"] + J["far_elbow"]) / 2
        r = elbow - hip
        dist = float(np.hypot(r[0], r[2]))
        theta = (mm / 1000) / max(dist, 0.1)
        c, s = np.cos(theta), np.sin(theta)
        for side in ("near", "far"):
            for j in UPPER:
                q = J[f"{side}_{j}"] - hip
                J[f"{side}_{j}"] = hip + np.array([c * q[0] + s * q[2], q[1], -s * q[0] + c * q[2]])
        return replace(p, joints=J)
    return adjust


def elbows_narrower(cm_total: float):
    def adjust(p):
        J = dict(p.joints)
        for side in ("near", "far"):
            for j in ("elbow", "wrist"):
                v = J[f"{side}_{j}"].copy()
                v[1] = np.sign(v[1]) * max(abs(v[1]) - cm_total / 200, 0.03)
                J[f"{side}_{j}"] = v
        return replace(p, joints=J)
    return adjust


def head_lower(cm: float):
    def adjust(p):
        return replace(p, head_offset=np.array([0.01, 0, -cm / 100]))
    return adjust


POSITIONS = {
    "pads_down_10mm": ("Arm pads 10 mm lower", pads_down(10)),
    "pads_down_20mm": ("Arm pads 20 mm lower", pads_down(20)),
    "elbows_narrower_3cm": ("Elbows 3 cm narrower", elbows_narrower(3)),
    "head_lower_3cm": ("Head 3 cm lower", head_lower(3)),
}


def plan(studies: list[str]) -> list[dict]:
    """The list of runs: each a dict of name, label, study, crank, mesh, yaw, adjust."""
    runs = [dict(name="baseline", label="Your position", study="baseline", crank=0, mesh="medium", yaw=0,
                 adjust=None)]
    if "position" in studies:
        runs += [dict(name=k, label=lbl, study="position", crank=0, mesh="medium", yaw=0, adjust=f)
                 for k, (lbl, f) in POSITIONS.items()]
    if "crank" in studies:
        runs += [dict(name=f"crank_{c:03d}", label=f"Cranks at {c}°", study="crank", crank=c, mesh="medium",
                      yaw=0, adjust=None) for c in (45, 90, 135)]
    if "mesh" in studies:
        runs += [dict(name=f"mesh_{m}", label=f"{m.title()} mesh", study="mesh", crank=0, mesh=m, yaw=0,
                      adjust=None) for m in ("coarse", "fine")]
    if "yaw" in studies:
        runs += [dict(name=f"yaw_{y:02d}", label=f"{y}° crosswind", study="yaw", crank=0, mesh="medium", yaw=y,
                      adjust=None) for y in (5, 10)]
    return runs


def build(a, root: Path, height_m: float, studies: list[str], *, body=None, bike=None, helmet="tt",
          aero_bars=True, hand_half_width_m=0.10, cores=4, iterations=500, mass_kg=None, ride=None,
          widths=None) -> Path:
    from . import cfd, openfoam
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    runs = plan(studies)
    for r in runs:
        d = root / r["name"]
        cfd.export(a, height_m, d / "geometry", r["crank"], hand_half_width_m, body, bike=bike, helmet=helmet,
                   aero_bars=aero_bars, adjust=r["adjust"], widths=widths)
        openfoam.write_case(d / "geometry", d / "openfoam_case", cores=cores, iterations=iterations,
                            mass_kg=mass_kg, ride=ride, mesh=r["mesh"], yaw_deg=r["yaw"])
    (root / "sweep.json").write_text(json.dumps(
        {"studies": studies, "height_m": height_m, "helmet": helmet, "mass_kg": mass_kg, "ride": ride,
         "runs": [{k: v for k, v in r.items() if k != "adjust"} for r in runs]}, indent=2))
    py = sys.executable or "python3"
    repo = Path(__file__).resolve().parent.parent
    script = root / "run_all.sh"
    script.write_text(f"""#!/bin/sh
# Runs every case in this sweep, one after another, then summarises.
# Safe to stop and start again: finished cases are skipped.
cd "$(dirname "$0")" || exit 1
HERE="$(pwd)"
for d in {" ".join(r["name"] for r in runs)}; do
  if [ -f "$d/openfoam_case/results/summary.json" ]; then echo "$d: already done"; continue; fi
  echo "=== $d  $(date '+%H:%M')"
  # clear anything left by an interrupted run, then mesh, solve and summarise
  (cd "$d/openfoam_case" && rm -rf processor* log.* postProcessing constant/polyMesh \\
     constant/extendedFeatureEdgeMesh results && find . -maxdepth 1 -regex './[0-9.]+' -exec rm -rf {{}} + ; \\
     ./run_docker.sh) > "$d/run.log" 2>&1 \\
    && echo "$d: done" || echo "$d: FAILED (see $d/run.log)"
done
cd "{repo}" && PERLUSTRO_PYTHON="${{PERLUSTRO_PYTHON:-{py}}}" && "$PERLUSTRO_PYTHON" -m perlustro.sweep --summarise "$HERE"
""")
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return root


# ------------------------------------------------------------------ summary

def summarise(root: Path) -> str:
    from .cfd_results import MPH, hms, speed_for, power_parts
    root = Path(root)
    meta = json.loads((root / "sweep.json").read_text())
    res = {}
    for r in meta["runs"]:
        f = root / r["name"] / "openfoam_case" / "results" / "summary.json"
        if f.exists():
            res[r["name"]] = {**r, **json.loads(f.read_text())}
    if "baseline" not in res:
        return "The baseline run hasn't finished yet."
    base = res["baseline"]
    mass = meta.get("mass_kg") or 84
    ride = meta.get("ride") or {}
    rho, crr, dt = ride.get("rho", 1.2), ride.get("crr", 0.004), ride.get("drivetrain", 0.025)
    v40, v25 = 40 / 3.6, 25 / MPH / 3.6

    def watts(cda, v):
        return power_parts(v, cda, mass, rho, crr, dt)["total_W"]

    def secs(cda, P, metres):
        return metres / speed_for(P, cda, mass, rho, crr, dt)

    L = ["# Perlustro CFD sweep", "",
         f"Baseline CdA **{base['cda']:.3f} m²** (cranks level, medium mesh, no wind). "
         f"Watts at the pedals, {mass:.0f} kg rider + bike, flat road. Times at 250 W.", ""]
    out = {"baseline_cda": base["cda"], "position": [], "crank": [], "mesh": [], "yaw": []}

    pos = [r for r in res.values() if r["study"] == "position"]
    if pos:
        pos.sort(key=lambda r: r["cda"])
        L += ["## Position changes, best first", "",
              "| Change | CdA (m²) | vs now | Watts saved at 25 mph / 40 km/h | Time saved 40 km | 180 km (112 mi) |",
              "|---|---|---|---|---|---|"]
        for r in pos:
            d = r["cda"] - base["cda"]
            w25, w40 = watts(base["cda"], v25) - watts(r["cda"], v25), watts(base["cda"], v40) - watts(r["cda"], v40)
            t40 = secs(base["cda"], 250, 40000) - secs(r["cda"], 250, 40000)
            t180 = secs(base["cda"], 250, 180000) - secs(r["cda"], 250, 180000)
            out["position"].append({"name": r["name"], "label": r["label"], "cda": r["cda"], "d_cda": d,
                                    "w_saved_25mph": w25, "w_saved_40kmh": w40, "s_saved_40k": t40,
                                    "s_saved_180k": t180})
            L.append(f"| {r['label']} | {r['cda']:.3f} | {d:+.3f} | {w25:+.1f} W / {w40:+.1f} W | "
                     f"{t40:+.0f} s | {t180 / 60:+.1f} min |")
        L += ["", "Positive = faster. Changes smaller than the mesh check's spread are within the noise.", ""]

    cr = [base] + [r for r in res.values() if r["study"] == "crank"]
    if len(cr) > 1:
        cr.sort(key=lambda r: r["crank"])
        mean = float(np.mean([r["cda"] for r in cr]))
        out["crank"] = [{"crank": r["crank"], "cda": r["cda"]} for r in cr]
        out["crank_mean_cda"] = mean
        L += ["## Through the pedal stroke", "", "| Cranks | CdA (m²) |", "|---|---|"]
        L += [f"| {r['crank']}° | {r['cda']:.3f} |" for r in cr]
        L += ["", f"Average over the stroke: **{mean:.3f} m²** ({mean - base['cda']:+.3f} vs cranks level). "
              "The other leg is half a turn behind, so 0-135° covers a full revolution.", ""]

    me = [r for r in res.values() if r["study"] == "mesh"] + [base]
    if len(me) > 1:
        order = {"coarse": 0, "medium": 1, "fine": 2}
        me.sort(key=lambda r: order[r["mesh"]])
        out["mesh"] = [{"mesh": r["mesh"], "cda": r["cda"]} for r in me]
        L += ["## Mesh check", "", "| Mesh | CdA (m²) | vs medium |", "|---|---|---|"]
        L += [f"| {r['mesh']} | {r['cda']:.3f} | {100 * (r['cda'] / base['cda'] - 1):+.1f}% |" for r in me]
        fine = next((r for r in me if r["mesh"] == "fine"), None)
        if fine:
            gap = abs(fine["cda"] - base["cda"])
            out["mesh_uncertainty"] = gap
            L += ["", f"Medium vs fine differ by {gap:.3f} m² ({100 * gap / base['cda']:.0f}%). Position changes "
                  "run on the same mesh compare better than that, because most of the error is shared.", ""]

    yw = [base] + [r for r in res.values() if r["study"] == "yaw"]
    if len(yw) > 1:
        yw.sort(key=lambda r: r["yaw"])
        out["yaw"] = [{"yaw": r["yaw"], "cda": r["cda"], "side_N": r.get("side_N")} for r in yw]
        L += ["## Crosswind", "", "| Yaw | CdA along the road (m²) | Side force |", "|---|---|---|"]
        L += [f"| {r['yaw']}° | {r['cda']:.3f} | {r.get('side_N', float('nan')):+.1f} N |" for r in yw]
        L += ["", "Most real riding is at 0-10° of apparent-wind yaw; deep wheels and a long helmet tail "
              "matter more here.", ""]
    L.append(f"Speed at 250 W in your current position: {speed_for(250, base['cda'], mass, rho, crr, dt) * 3.6 * MPH:.1f} mph "
             f"({speed_for(250, base['cda'], mass, rho, crr, dt) * 3.6:.1f} km/h), "
             f"40 km in {hms(secs(base['cda'], 250, 40000))}, 180 km in {hms(secs(base['cda'], 250, 180000))}.")
    text = "\n".join(L) + "\n"
    (root / "sweep_summary.md").write_text(text)
    (root / "sweep_summary.json").write_text(json.dumps(out, indent=2))
    _charts(root, out)
    return text


def _charts(root: Path, out: dict) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    panels = [k for k in ("position", "crank", "mesh", "yaw") if out.get(k)]
    if not panels:
        return
    fig, axs = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.8))
    axs = np.atleast_1d(axs)
    for ax, k in zip(axs, panels):
        if k == "position":
            d = out[k]
            ax.barh([r["label"] for r in d][::-1], [r["w_saved_25mph"] for r in d][::-1],
                    color=["#2a9d5c" if r["w_saved_25mph"] > 0 else "#c0392b" for r in d][::-1])
            ax.set_xlabel("watts saved at 25 mph")
            ax.axvline(0, color="k", lw=0.8)
        else:
            x = [r[{"crank": "crank", "mesh": "mesh", "yaw": "yaw"}[k]] for r in out[k]]
            ax.plot([str(v) for v in x], [r["cda"] for r in out[k]], "o-")
            ax.set_ylabel("CdA (m²)")
            ax.set_xlabel({"crank": "crank angle (°)", "mesh": "mesh", "yaw": "yaw (°)"}[k])
        ax.set_title(k.title())
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(root / "sweep_chart.png", dpi=130)
    plt.close(fig)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("video", nargs="?")
    p.add_argument("--summarise", metavar="SWEEP_DIR", help="only write the summary of a sweep folder")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--duration", type=float, default=15.0)
    p.add_argument("--mode", choices=["triathlon", "road"], default="triathlon")
    p.add_argument("--studies", default="position,crank,mesh,yaw")
    p.add_argument("--helmet", choices=["tt", "road", "none"], default="tt")
    p.add_argument("--cores", type=int, default=4)
    p.add_argument("--iterations", type=int, default=500)
    p.add_argument("--no-outline", action="store_true", help="don't measure body thickness from the video")
    p.add_argument("--widths-from", metavar="ANALYSIS_DIR",
                   help="use the body widths measured in a diagonal-view analysis (its report.json)")
    p.add_argument("--out", default="output")
    args = p.parse_args(argv)
    if args.summarise:
        print(summarise(Path(args.summarise)))
        return 0
    if not args.video:
        p.error("give a video, or --summarise SWEEP_DIR")
    from . import bike as bike_mod, cfd, profile as profile_mod, silhouette
    from .run import run
    out = Path(args.out)
    prof = profile_mod.load(out / "profile.json")
    g = bike_mod.load(out / "bike.json")
    height = (prof.height_cm or 180) / 100
    print("Analysing the video ...")
    r = run(args.video, mode=args.mode, start_s=args.start, duration_s=args.duration, out_root=args.out,
            profile=prof)
    a = r.analysis
    body = {}
    if not args.no_outline:
        print("Measuring body thickness from the outline ...")
        J = a.joints
        px = (np.nanmedian(np.linalg.norm(J["hip"] - J["knee"], axis=1))
              + np.nanmedian(np.linalg.norm(J["knee"] - J["ankle"], axis=1)))
        scale = (cfd.THIGH + cfd.SHANK) * height / px
        n = len(r.frame_indices)
        got = silhouette.measure(r.video, r.frame_indices, J, list(range(0, n, max(1, n // 40))), scale)
        body, _ = silhouette.body_from_outline(got, height)
    body.update(prof.body())
    half = ((prof.pad_width_cm or 20) if args.mode == "triathlon" else (prof.hood_width_cm or 40)) / 200
    mass = (prof.weight_kg + g.bike_weight_kg) if prof.weight_kg else None
    root = out / "sweeps" / f"{Path(args.video).stem}_{time.strftime('%Y%m%d_%H%M')}"
    studies = [s.strip() for s in args.studies.split(",") if s.strip()]
    print(f"Building {len(plan(studies))} cases in {root} ...")
    build(a, root, height, studies, body=body, bike=g, helmet=args.helmet, aero_bars=args.mode == "triathlon",
          hand_half_width_m=half, cores=args.cores, iterations=args.iterations, mass_kg=mass, ride=prof.ride(),
          widths=(json.loads((Path(args.widths_from) / "report.json").read_text()).get("widths_m")
                  if args.widths_from else None))
    print(f"Done. Run them with:\n  {root / 'run_all.sh'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

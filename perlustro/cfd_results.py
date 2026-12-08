"""Turn a finished Perlustro OpenFOAM run into drag numbers and flow pictures.

Copied into every case as results.py; run it from the case folder after the
solver finishes (run_docker.sh does this). Needs numpy; the pictures also
need matplotlib. Writes results/summary.md, results/summary.json and PNGs.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys

import numpy as np

PARTS = {"rider": "Rider", "frame": "Frame, bars, saddle", "wheel_front": "Front wheel", "wheel_rear": "Rear wheel"}
G = 9.81
MPH = 1 / 1.609344          # km/h -> mph
KM_PER_MI = 1.609344
CRR = 0.004        # good race tyres, latex tubes or tubeless, smooth tarmac
DRIVETRAIN = 0.025  # clean chain: ~2.5% of pedal power lost before the wheel


def air_density(temp_c: float = 20.0, elevation_m: float = 0.0) -> float:
    """Dry air density (kg/m³) from temperature and elevation (standard pressure)."""
    p = 101325 * (1 - 2.25577e-5 * elevation_m) ** 5.25588
    return p / (287.05 * (temp_c + 273.15))


def power_parts(v, cda, mass, rho=1.2, crr=CRR, drivetrain=DRIVETRAIN, spin_w_at_ref=0.0, v_ref=11.11):
    """Power (W) the rider must put into the pedals to hold speed v (m/s) on flat road, no wind."""
    aero = 0.5 * rho * cda * v**3
    roll = crr * mass * G * v if mass else 0.0
    spin = spin_w_at_ref * (v / v_ref) ** 3
    wheel = aero + roll + spin
    total = wheel / (1 - drivetrain)
    return {"aero_W": aero, "rolling_W": roll, "spin_W": spin, "drivetrain_W": total - wheel, "total_W": total}


def speed_for(power, cda, mass, rho=1.2, crr=CRR, drivetrain=DRIVETRAIN, spin_w_at_ref=0.0, v_ref=11.11):
    """Flat-road speed (m/s) for a pedal power (W)."""
    lo, hi = 0.1, 40.0
    for _ in range(80):
        v = (lo + hi) / 2
        need = power_parts(v, cda, mass, rho, crr, drivetrain, spin_w_at_ref, v_ref)["total_W"]
        lo, hi = (v, hi) if need < power else (lo, v)
    return v


def hms(seconds: float) -> str:
    m = int(round(seconds / 60))
    return f"{m // 60}:{m % 60:02d}"


def read_dat(pattern):
    """Columns of an OpenFOAM function-object .dat file (last restart wins)."""
    rows, head = {}, None
    for f in sorted(glob.glob(pattern)):
        for line in open(f):
            if line.startswith("#"):
                parts = line[1:].split()
                if parts and parts[0] == "Time":
                    head = parts
                continue
            v = line.replace("(", " ").replace(")", " ").split()
            if head and len(v) == len(head):
                rows[float(v[0])] = list(map(float, v))
    if not rows:
        return None
    arr = np.array([rows[k] for k in sorted(rows)])
    return {h: arr[:, i] for i, h in enumerate(head)}


def tail_stats(x, n=100):
    t = np.asarray(x)[-n:]
    return float(t.mean()), float(t.std()), len(t)


def summarise(case="."):
    info = json.load(open(os.path.join(case, "case_info.json")))
    U, rho = info["speed_ms"], info["rho"]
    q = 0.5 * rho * U**2
    out = {"speed_kmh": U * 3.6, "parts": {}}
    tot = read_dat(os.path.join(case, "postProcessing/total/*/coefficient*.dat"))
    if tot is None:
        sys.exit("No force output yet: has the solver run? (postProcessing/total)")
    out["iterations"] = int(tot["Time"][-1])
    cda, sd, n = tail_stats(tot["Cd"])
    out["cda"], out["cda_wobble"], out["averaged_over"] = cda, sd, n
    out["lift_N"] = tail_stats(tot["Cl"])[0] * q
    if "Cs" in tot:
        out["side_N"] = tail_stats(tot["Cs"])[0] * q
    for p in PARTS:
        d = read_dat(os.path.join(case, f"postProcessing/{p}/*/coefficient*.dat"))
        if d is not None:
            out["parts"][p] = tail_stats(d["Cd"])[0]
    f = read_dat(os.path.join(case, "postProcessing/forces_total/*/force*.dat"))
    hx, hy = info.get("heading", [1, 0, 0])[:2]
    ax, ay = info.get("axle", [0, 1, 0])[:2]
    out["yaw_deg"] = info.get("yaw_deg", 0)
    out["mesh"] = info.get("mesh", "medium")
    if f is not None and "pressure_x" in f:
        px = -tail_stats(f["pressure_x"] * hx + f["pressure_y"] * hy)[0]
        vx = -tail_stats(f["viscous_x"] * hx + f["viscous_y"] * hy)[0]
        out["pressure_share"] = px / (px + vx) if px + vx else None
    spin = 0.0
    out["spin_W"] = {}
    for w in ("wheel_front", "wheel_rear"):
        m = read_dat(os.path.join(case, f"postProcessing/spin_{w}/*/moment*.dat"))
        if m is not None:
            my = tail_stats(m["total_x"] * ax + m["total_y"] * ay)[0]
            watts = abs(my * info["omega"])
            out["spin_W"][w] = watts
            spin += watts
    out["drag_N"] = cda * q
    out["drag_W"] = cda * q * U
    rho_ride = info.get("rho_ride", rho)
    crr = info.get("crr", CRR)
    dt = info.get("drivetrain", DRIVETRAIN)
    mass = info.get("mass_kg")
    out.update(rho_ride=rho_ride, crr=crr, drivetrain=dt, mass_kg=mass)
    # Which CdA to use for watts and speeds: a field-tested CdA beats the model.
    field = info.get("field_cda")
    use = field or cda
    out["cda_used"] = use
    if field:
        out["field_cda"] = field
        out["field_factor"] = field / cda
    out["power_table"] = []
    for mph in (18, 20, 22, 24, 26, 28):
        v = mph / MPH / 3.6
        out["power_table"].append({"mph": mph, "kmh": mph / MPH,
                                   **power_parts(v, use, mass, rho_ride, crr, dt, spin, U)})
    out["watts_per_0.01_cda_at_40"] = 0.5 * rho_ride * 0.01 * (40 / 3.6) ** 3
    A = info.get("total_frontal_area")
    if A:
        out["frontal_area"] = A
        out["cd"] = cda / A
    if mass:
        out["speeds"] = []
        for P in (150, 200, 250, 300):
            v = speed_for(P, use, mass, rho_ride, crr, dt, spin, U)
            out["speeds"].append({"watts": P, "kmh": v * 3.6, "mph": v * 3.6 * MPH,
                                  "t_40k": hms(40000 / v), "t_90k": hms(90000 / v), "t_180k": hms(180000 / v)})
    return out, tot


def write_summary(out, path_md, path_json):
    json.dump(out, open(path_json, "w"), indent=2)
    L = [f"# Drag results at {out['speed_kmh']:.0f} km/h / {out['speed_kmh'] * MPH:.1f} mph "
         f"({out['iterations']} iterations)", ""]
    wob = out["cda_wobble"]
    L.append(f"**CdA {out['cda']:.3f} m²** (rider + bike, wheels spinning)  ")
    L.append(f"Drag {out['drag_N']:.1f} N ({out['drag_N'] * 0.224809:.1f} lbf), about **{out['drag_W']:.0f} W** "
             f"of air drag alone at {out['speed_kmh']:.0f} km/h ({out['speed_kmh'] * MPH:.1f} mph)" + (f", plus {sum(out['spin_W'].values()):.1f} W to spin the wheels"
                                                 if out.get("spin_W") else "") + ".")
    if "cd" in out:
        L.append(f"Frontal area {out['frontal_area']:.3f} m², so Cd ≈ {out['cd']:.2f}.")
    steady = "steady" if wob < 0.005 else ("still moving a little" if wob < 0.015 else "not settled: run more iterations")
    L.append(f"Wobble over the last {out['averaged_over']} iterations: ±{wob:.4f} m² ({steady}).")
    L += ["", "## Where the drag comes from", "", "| Part | CdA (m²) | Share |", "|---|---|---|"]
    for p, v in out["parts"].items():
        L.append(f"| {PARTS[p]} | {v:.3f} | {100 * v / out['cda']:.0f}% |")
    if out.get("pressure_share") is not None:
        L.append("")
        L.append(f"Pressure (shape) drag {100 * out['pressure_share']:.0f}%, skin friction "
                 f"{100 * (1 - out['pressure_share']):.0f}%.")
    L.append(f"Lift {out['lift_N']:+.1f} N" + (f", side force {out['side_N']:+.1f} N" if "side_N" in out else "") + ".")
    if out.get("spin_W"):
        L.append("Power to spin the wheels: " + ", ".join(
            f"{PARTS[k].lower()} {v:.1f} W" for k, v in out["spin_W"].items()) + ".")
    L += ["", "## Power at the pedals to hold a speed (flat road, no wind)", ""]
    basis = (f"your field-tested CdA {out['field_cda']:.3f} m²" if out.get("field_cda")
             else f"the model's CdA {out['cda']:.3f} m²")
    L.append(f"Using {basis}, air density {out['rho_ride']:.3f} kg/m³, rolling resistance Crr {out['crr']}"
             + (f" on {out['mass_kg']:.0f} kg rider + bike" if out.get("mass_kg") else " (add your weight for this)")
             + f", and {100 * out['drivetrain']:.1f}% drivetrain loss.")
    L += ["", "| Speed | Air drag | Rolling | Wheel spin | Drivetrain | **Total** |", "|---|---|---|---|---|---|"]
    for r in out["power_table"]:
        L.append(f"| {r['mph']} mph ({r['kmh']:.1f} km/h) | {r['aero_W']:.0f} W | {r['rolling_W']:.0f} W | "
                 f"{r['spin_W']:.0f} W | {r['drivetrain_W']:.0f} W | **{r['total_W']:.0f} W** |")
    L.append("")
    L.append(f"Each 0.01 m² of CdA is worth about {out['watts_per_0.01_cda_at_40']:.1f} W at 40 km/h (24.9 mph).")
    if out.get("speeds"):
        L += ["", "## Speed and time on a flat course", "",
              "| Power | Speed | 40 km (24.9 mi) | 90 km (56 mi) | 180 km (112 mi) |", "|---|---|---|---|---|"]
        for r in out["speeds"]:
            L.append(f"| {r['watts']} W | {r['mph']:.1f} mph ({r['kmh']:.1f} km/h) | {r['t_40k']} | "
                     f"{r['t_90k']} | {r['t_180k']} |")
    if out.get("speeds") and not out.get("field_cda"):
        alt = [(c, speed_for(200, c, out["mass_kg"], out["rho_ride"], out["crr"], out["drivetrain"]) * 3.6)
               for c in (0.24, 0.27, 0.30)]
        L += ["", "Real riders usually measure higher than this smooth model (0.24–0.30 m² on a road bike with "
              "clip-ons). At 200 W that would be " + ", ".join(f"{k * MPH:.1f} mph at {c:.2f}" for c, k in alt)
              + ". A field test pins down your real number."]
    if out.get("field_factor"):
        L += ["", f"Your field test is {out['field_factor']:.2f}× the model's CdA. Use that factor on other "
              "positions you model the same way."]
    L += ["", "Rough body and coarse mesh: compare positions run the same way rather than",
          "trusting the absolute number."]
    open(path_md, "w").write("\n".join(L) + "\n")
    return "\n".join(L)


# ---------------------------------------------------------------- pictures

def read_raw(path):
    """OpenFOAM raw surface file: x y z then the field value(s)."""
    try:
        a = np.loadtxt(path, comments="#", ndmin=2)
    except (OSError, ValueError):
        return None
    return a if a.size else None


def find_raw(case, surface, field):
    for pat in (f"postProcessing/slices/*/{field}_{surface}.raw", f"postProcessing/slices/*/{surface}/{field}.raw",
                f"postProcessing/slices/*/{surface}_{field}.raw", f"postProcessing/slices/*/*{surface}*{field}*.raw"):
        hits = sorted(glob.glob(os.path.join(case, pat)), key=lambda s: float(s.split(os.sep)[-2]
                                                                              if s.split(os.sep)[-2].replace('.', '').isdigit()
                                                                              else 0))
        if hits:
            return hits[-1]
    return None


def _triangulate(x, y, max_edge):
    import matplotlib.tri as mtri
    tri = mtri.Triangulation(x, y)
    t = tri.triangles
    e = np.max([np.hypot(x[t[:, i]] - x[t[:, (i + 1) % 3]], y[t[:, i]] - y[t[:, (i + 1) % 3]]) for i in range(3)], axis=0)
    tri.set_mask(e > max_edge)
    return tri


def plane_picture(case, surface, info, outpng, title, kind):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fU, fp = find_raw(case, surface, "U"), find_raw(case, surface, "p")
    if not fU:
        return False
    Ua = read_raw(fU)
    pa = read_raw(fp) if fp else None
    if Ua is None:
        return False
    U0 = info["speed_ms"]
    normal = np.abs(np.array(info["planes"][surface]["normal"]))
    ax_i = [i for i in range(3) if normal[i] < 0.5]
    X, Y = Ua[:, ax_i[0]], Ua[:, ax_i[1]]
    if ax_i == [1, 2] or ax_i == [0, 1]:
        pass
    vel = Ua[:, 3:6]
    # crop to the interesting region around the bike
    hx = (X > -2.5) & (X < 1.5) if ax_i[0] == 0 else (np.abs(X) < 0.9)
    hy = (Y < 1.9) if ax_i[1] == 2 else (np.abs(Y) < 0.9)
    keep = hx & hy
    X, Y, vel = X[keep], Y[keep], vel[keep]
    if len(X) < 20:
        return False
    # Points are face centres of the cut, which can be finer near the body.
    tri = _triangulate(X, Y, max_edge=0.12)
    fig, ax = plt.subplots(figsize=(11, 6.5) if ax_i[0] == 0 else (7, 7))
    if kind == "speed":
        # in the rider's frame the air comes at -x; show speed relative to the free stream
        val = np.linalg.norm(vel, axis=1) / U0
        cs = ax.tricontourf(tri, val, levels=np.linspace(0, 1.3, 27), cmap="turbo", extend="both")
        fig.colorbar(cs, ax=ax, label="air speed / riding speed", shrink=0.8)
        try:
            import matplotlib.tri as mtri
            gx = np.linspace(X.min(), X.max(), 260)
            gy = np.linspace(Y.min(), Y.max(), 160)
            GX, GY = np.meshgrid(gx, gy)
            ui = mtri.LinearTriInterpolator(tri, vel[:, ax_i[0]])(GX, GY)
            vi = mtri.LinearTriInterpolator(tri, vel[:, ax_i[1]])(GX, GY)
            ax.streamplot(gx, gy, np.ma.filled(ui, np.nan), np.ma.filled(vi, np.nan), color="white",
                          linewidth=0.6, density=1.6, arrowsize=0.6)
        except Exception:
            pass
    else:
        # total-pressure loss: 0 = undisturbed air, 1 = all energy gone (the wake)
        p = pa[keep][:, 3] if pa is not None and len(pa) == len(Ua) else np.zeros(len(X))
        cpt = (p + 0.5 * np.sum(vel**2, axis=1)) / (0.5 * U0**2)
        loss = np.clip(1 - cpt, 0, 1.2)
        cs = ax.tricontourf(tri, loss, levels=np.linspace(0, 1, 21), cmap="magma_r", extend="max")
        fig.colorbar(cs, ax=ax, label="energy lost by the air (total-pressure loss)", shrink=0.8)
    names = "xyz"
    ax.set_xlabel(f"{names[ax_i[0]]} (m)" + ("  ← air flows this way" if ax_i[0] == 0 else ""))
    ax.set_ylabel(f"{names[ax_i[1]]} (m)")
    ax.set_aspect("equal")
    ax.set_facecolor("#555")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(outpng, dpi=130)
    plt.close(fig)
    return True


def surface_picture(case, info, outpng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = find_raw(case, "body", "p")
    if not f:
        return False
    a = read_raw(f)
    if a is None:
        return False
    cp = a[:, 3] / (0.5 * info["speed_ms"] ** 2)
    fig, axs = plt.subplots(1, 2, figsize=(13, 6), gridspec_kw={"width_ratios": [1, 1.8]})
    for ax, (i, j, depth, sgn, title) in zip(axs, [(1, 2, 0, 1, "From the front"), (0, 2, 1, 1, "From the side")]):
        order = np.argsort(sgn * a[:, depth])   # draw the nearest faces last
        sc = ax.scatter(a[order, i], a[order, j], c=cp[order], s=2, cmap="coolwarm", vmin=-1.2, vmax=1.0)
        ax.set_aspect("equal")
        ax.set_title(title)
    fig.colorbar(sc, ax=axs, label="pressure coefficient (red = air pushing, blue = suction)", shrink=0.8)
    fig.savefig(outpng, dpi=130)
    plt.close(fig)
    return True


def convergence_picture(case, outpng):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for p, label in [("total", "Total"), *PARTS.items()]:
        d = read_dat(os.path.join(case, f"postProcessing/{p}/*/coefficient*.dat"))
        if d is not None:
            ax.plot(d["Time"], d["Cd"], label=label, lw=2 if p == "total" else 1)
    ax.set_xlabel("iteration")
    ax.set_ylabel("CdA (m²)")
    ax.set_ylim(bottom=0)
    hi = ax.get_ylim()[1]
    ax.set_ylim(0, min(hi, 1.0))
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(outpng, dpi=110)
    plt.close(fig)


def main(case="."):
    os.makedirs(os.path.join(case, "results"), exist_ok=True)
    out, _ = summarise(case)
    text = write_summary(out, os.path.join(case, "results/summary.md"), os.path.join(case, "results/summary.json"))
    print(text)
    try:
        import matplotlib  # noqa: F401
    except ImportError:
        print("\nInstall matplotlib for the flow pictures: pip install matplotlib")
        return
    info = json.load(open(os.path.join(case, "case_info.json")))
    made = []
    convergence_picture(case, os.path.join(case, "results/convergence.png"))
    made.append("convergence.png")
    pics = [("side_mid", "Through the bike's centre line", "speed"),
            ("side_leg", "Through the near leg (10 cm from centre)", "speed"),
            ("top_hip", "From above, at hip height", "speed"),
            ("top_knee", "From above, at knee height", "speed"),
            ("wake_near", "Wake just behind the rider (looking forward)", "wake"),
            ("wake_far", "Wake 1 m behind the rider", "wake")]
    for s, title, kind in pics:
        if plane_picture(case, s, info, os.path.join(case, f"results/{s}.png"), title, kind):
            made.append(f"{s}.png")
    if surface_picture(case, info, os.path.join(case, "results/surface_pressure.png")):
        made.append("surface_pressure.png")
    print("\nPictures in results/: " + ", ".join(made))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")

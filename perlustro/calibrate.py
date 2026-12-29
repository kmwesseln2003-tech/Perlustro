"""Measure your real CdA (and optionally Crr) from a ride with a power meter.

Virtual elevation (Robert Chung's method): from power, speed and the bike's
physics we can rebuild the road's elevation profile. If the guessed CdA is
right, the rebuilt profile matches the real one (or, on a loop, returns to the
same height every lap). We solve for the CdA (and Crr) that make it match.

Per sample (flat-earth, no wind):
    P*(1-drivetrain) = v * (m g sin(slope) + Crr m g + m a + 0.5 rho CdA v^2)
so the height gained over dt is
    dh = v dt * slope = [P*eff/(m g) - v a/g - Crr v - rho CdA v^3/(2 m g)] dt
which is linear in Crr and CdA, so a least-squares fit gives both directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .cfd_results import DRIVETRAIN, G


@dataclass
class Ride:
    t: np.ndarray            # seconds from start
    power: np.ndarray        # W
    speed: np.ndarray        # m/s
    altitude: np.ndarray | None   # m (None if the file has none)
    distance: np.ndarray | None   # m
    source: str = ""


@dataclass
class Fit:
    cda: float
    crr: float
    crr_fitted: bool
    rmse_m: float             # how far virtual and real elevation differ (m)
    method: str               # "altitude" or "loop"
    n: int
    t: np.ndarray
    virtual_elev: np.ndarray
    real_elev: np.ndarray | None
    mean_speed: float
    mean_power: float
    warnings: list[str]


def read_fit(path) -> Ride:
    import fitdecode
    rows = []
    with fitdecode.FitReader(str(path)) as fr:
        for frame in fr:
            if not isinstance(frame, fitdecode.FitDataMessage) or frame.name != "record":
                continue
            def get(*names):
                for n in names:
                    if frame.has_field(n):
                        v = frame.get_value(n)
                        if v is not None:
                            return v
                return None
            ts = get("timestamp")
            if ts is None:
                continue
            rows.append((ts.timestamp(), get("power"), get("enhanced_speed", "speed"),
                         get("enhanced_altitude", "altitude"), get("distance")))
    if not rows:
        raise ValueError("No data records found in the .fit file.")
    a = np.array([[np.nan if x is None else float(x) for x in r] for r in rows])
    return _ride(a[:, 0] - a[0, 0], a[:, 1], a[:, 2], a[:, 3], a[:, 4], Path(path).name)


def read_csv(path) -> Ride:
    """CSV with columns time (s), power (W), speed (m/s or km/h), optional altitude (m), distance (m)."""
    import pandas as pd
    df = pd.read_csv(path)
    cols = {c.lower().strip(): c for c in df.columns}
    def col(*names):
        for n in names:
            for k, c in cols.items():
                if k.startswith(n):
                    return df[c].to_numpy(float)
        return None
    t = col("time", "secs", "seconds")
    p = col("power", "watts")
    v = col("speed")
    kmh = col("speed_kmh", "kph", "km/h")
    if kmh is not None:
        v = kmh / 3.6
    if t is None or p is None or v is None:
        raise ValueError("The CSV needs time, power and speed columns.")
    return _ride(t - t[0], p, v, col("alt", "elev"), col("dist"), Path(path).name)


def read_ride(path) -> Ride:
    return read_csv(path) if str(path).lower().endswith(".csv") else read_fit(path)


def _ride(t, p, v, alt, dist, source):
    ok = ~np.isnan(t)
    t, p, v = t[ok], p[ok], v[ok]
    alt = alt[ok] if alt is not None else None
    dist = dist[ok] if dist is not None else None
    if alt is not None and np.isnan(alt).mean() > 0.5:
        alt = None
    if dist is not None and np.isnan(dist).mean() > 0.5:
        dist = None
    if np.isnan(p).mean() > 0.5 or not np.nanmax(p) > 0:
        # Without this, missing power reads as 0 W and the fit returns a made-up CdA.
        raise ValueError("This ride has no usable power data. Measuring CdA needs a power meter that was "
                         "paired and recording for the ride.")
    p = np.nan_to_num(p, nan=0.0)
    if np.isnan(v).mean() > 0.5:
        raise ValueError("This ride has no speed data. Calibration needs a speed sensor or GPS speed.")
    v = np.interp(t, t[~np.isnan(v)], v[~np.isnan(v)])
    if alt is not None:
        alt = np.interp(t, t[~np.isnan(alt)], alt[~np.isnan(alt)])
    return Ride(t, p, v, alt, dist, source)


def _terms(ride: Ride, mass: float, drivetrain: float, rho: float):
    """Per-step height-gain terms: dh = A - Crr*B - CdA*C (metres per step)."""
    t, p, v = ride.t, ride.power, ride.speed
    dt = np.diff(t, prepend=t[0])
    dt[0] = 0.0
    dt = np.clip(dt, 0, 5)                          # pauses in recording
    vm = np.maximum(v, 0.5)
    acc = np.gradient(v, t) if len(t) > 2 else np.zeros_like(v)
    A = (p * (1 - drivetrain) / (mass * G) - v * acc / G) * dt
    B = v * dt
    C = rho * v**3 / (2 * mass * G) * dt
    moving = v > 2.0
    return A * moving, B * moving, C * moving, vm


def fit(ride: Ride, mass: float, *, rho: float = 1.2, drivetrain: float = DRIVETRAIN,
        crr: float | None = 0.004, t_from: float | None = None, t_to: float | None = None,
        method: str = "auto") -> Fit:
    """Solve for CdA (and Crr if crr is None).

    method "altitude": match the recorded elevation (barometric altimeter is best).
    method "loop": assume the section starts and ends at the same place (out-and-back
    or whole laps), so virtual elevation must come back to zero; this fixes one
    unknown, so Crr must be given.
    """
    sel = np.ones_like(ride.t, bool)
    if t_from is not None:
        sel &= ride.t >= t_from
    if t_to is not None:
        sel &= ride.t <= t_to
    r = Ride(ride.t[sel], ride.power[sel], ride.speed[sel],
             None if ride.altitude is None else ride.altitude[sel],
             None if ride.distance is None else ride.distance[sel], ride.source)
    if len(r.t) < 60:
        raise ValueError("Pick at least a minute of riding.")
    A, B, C, _ = _terms(r, mass, drivetrain, rho)
    cA, cB, cC = np.cumsum(A), np.cumsum(B), np.cumsum(C)
    warnings = []
    if method == "auto":
        method = "altitude" if r.altitude is not None else "loop"
    if method == "altitude":
        if r.altitude is None:
            raise ValueError("No elevation in this file; use the loop method.")
        h = r.altitude - r.altitude[0]
        # h ≈ cA - Crr cB - CdA cC + offset
        if crr is None:
            M = np.c_[-cB, -cC, np.ones_like(cA)]
            sol, *_ = np.linalg.lstsq(M, h - cA, rcond=None)
            crr_v, cda_v = float(sol[0]), float(sol[1])
        else:
            M = np.c_[-cC, np.ones_like(cA)]
            sol, *_ = np.linalg.lstsq(M, h - cA + crr * cB, rcond=None)
            crr_v, cda_v = float(crr), float(sol[0])
    else:
        if crr is None:
            raise ValueError("The loop method can only find CdA: set Crr.")
        crr_v = float(crr)
        if cC[-1] <= 0:
            raise ValueError("Not enough moving data.")
        cda_v = float((cA[-1] - crr_v * cB[-1]) / cC[-1])
        warnings.append("Loop method: the section must start and finish at the same spot.")
    ve = cA - crr_v * cB - cda_v * cC
    real = None
    if r.altitude is not None:
        real = r.altitude - r.altitude[0]
        off = np.mean(real - ve)
        ve = ve + off
        rmse = float(np.sqrt(np.mean((ve - real) ** 2)))
    else:
        rmse = float("nan")              # the loop closes by construction
    mv = r.speed > 2
    if mv.mean() < 0.8:
        warnings.append(f"{(1 - mv.mean()) * 100:.0f}% of the section is stopped or very slow; those parts are ignored.")
    if np.std(r.speed[mv]) < 0.6 and crr is None:
        warnings.append("Speed hardly varies, so CdA and Crr are hard to separate. Fix Crr, or ride the section "
                        "at two different speeds.")
    if not (0.15 <= cda_v <= 0.5):
        warnings.append(f"CdA {cda_v:.3f} m² is outside the usual 0.15–0.50 range: check mass, wind and the section.")
    if not (0.002 <= crr_v <= 0.012):
        warnings.append(f"Crr {crr_v:.4f} is outside the usual 0.002–0.012 range.")
    return Fit(cda_v, crr_v, crr is None, rmse, method, int(mv.sum()), r.t, ve, real,
               float(np.mean(r.speed[mv])), float(np.mean(r.power[mv])), warnings)


def synthetic_ride(cda=0.27, crr=0.0045, mass=84.0, rho=1.2, drivetrain=DRIVETRAIN, laps=4, noise=True, seed=0):
    """A hilly loop ridden at varying power, for tests and demos."""
    rng = np.random.default_rng(seed)
    lap_len = 3000.0
    dt = 1.0
    x, v, t = 0.0, 8.0, 0.0
    T, P, Vv, H, D = [], [], [], [], []
    def height(x):
        s = (x % lap_len) / lap_len * 2 * np.pi
        return 8 * np.sin(s) + 3 * np.sin(3 * s + 1)
    while x < laps * lap_len:
        p = 220 + 60 * np.sin(t / 90) + (rng.normal(0, 15) if noise else 0)
        h0 = height(x)
        slope = (height(x + v * dt) - h0) / max(v * dt, 1e-3)
        f = (p * (1 - drivetrain) / v - mass * G * (slope + crr) - 0.5 * rho * cda * v * v) / mass
        T.append(t); P.append(p); Vv.append(v); H.append(h0); D.append(x)
        v = max(2.5, v + f * dt)
        x += v * dt
        t += dt
    T, P, V, H, D = map(np.array, (T, P, Vv, H, D))
    if noise:
        H = H + rng.normal(0, 0.15, len(H))
    return Ride(T, P, V, H, D, "synthetic")

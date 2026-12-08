"""Rough aerodynamic estimates for comparing positions.

These are estimates, not wind-tunnel numbers. They are most useful for
comparing two positions of the same rider filmed the same way.

Side view (any position): projected frontal area of the body from
  Heil (2001), Eur J Appl Physiol 85:358-366:
      A_p [m²] = 0.00433 · STA^0.172 · TA^0.0965 · m^0.762
  STA = seat-tube angle (deg), TA = trunk angle from horizontal (deg),
  m = body mass (kg). Fitted on 21 cyclists, TA 5-25°, STA 70-80°,
  r² = 0.73, SEE = 0.017 m². We use the angle of the bottom-bracket-to-hip
  line as the effective seat angle and clamp inputs to the fitted range.

Front view: measured frontal area of the rider's silhouette, scaled with
  a width you know (arm-pad or hood centre-to-centre width).

Drag area: CdA ≈ Cd · (A_body + A_bike) with Cd 0.60-0.75 and a bike
  frontal area of about 0.05 m². Typical CdA: aggressive TT 0.23-0.26,
  moderate TT 0.27-0.30 (Roadman Cycling), road hoods about 0.32-0.40.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

BIKE_AREA_M2 = 0.05
CD_RANGE = (0.60, 0.75)


@dataclass
class AeroEstimate:
    frontal_area_m2: float
    cda_low: float
    cda_high: float
    method: str
    inputs: dict
    notes: list[str]

    @property
    def cda_mid(self) -> float:
        return (self.cda_low + self.cda_high) / 2


def _cda(area: float) -> tuple[float, float]:
    total = area + BIKE_AREA_M2
    return CD_RANGE[0] * total, CD_RANGE[1] * total


def effective_seat_angle(hip: np.ndarray, bb: np.ndarray) -> float:
    """Angle of the BB-to-hip line from horizontal, degrees (image y down)."""
    d = np.nanmedian(hip, axis=0) - np.asarray(bb)
    return float(np.degrees(np.arctan2(-d[1], abs(d[0]))))


def from_side(torso_deg: float, seat_deg: float, mass_kg: float) -> AeroEstimate:
    notes = []
    ta = float(np.clip(torso_deg, 5, 25))
    sta = float(np.clip(seat_deg, 70, 80))
    if ta != torso_deg:
        notes.append(f"Torso angle {torso_deg:.0f}° is outside the 5-25° the model was built on, "
                     "so the estimate is less reliable." if torso_deg > 25 else
                     f"Torso angle {torso_deg:.0f}° is lower than the model's 5° floor.")
    if sta != seat_deg:
        notes.append(f"Effective seat angle {seat_deg:.1f}° is {'steeper' if seat_deg > 80 else 'slacker'} than the "
                     "70-80° the model was built on, so it was treated as "
                     f"{sta:.0f}°.")
    area = 0.00433 * sta**0.172 * ta**0.0965 * mass_kg**0.762
    if torso_deg > 25:
        # Outside the model: rough extrapolation of +1.2% area per degree more upright,
        # which lands road-hoods positions (40-50°) near published CdA of 0.32-0.40.
        area *= 1 + 0.012 * (torso_deg - 25)
    lo, hi = _cda(area)
    return AeroEstimate(area, lo, hi, "side-view model (Heil 2001)",
                        {"torso_deg": torso_deg, "seat_deg": seat_deg, "mass_kg": mass_kg}, notes)


def from_front(mask_area_px: float, ref_px: float, ref_m: float) -> AeroEstimate:
    """Frontal area from a silhouette, scaled with a known width (e.g. pad centres)."""
    scale = ref_m / ref_px
    area = mask_area_px * scale**2
    lo, hi = _cda(area)
    return AeroEstimate(area, lo, hi, "front-view silhouette",
                        {"mask_area_px": mask_area_px, "ref_px": ref_px, "ref_m": ref_m}, [])

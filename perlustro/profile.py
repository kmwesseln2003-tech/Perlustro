"""Rider profile (height, weight, cockpit widths), kept on this computer only."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass
class Profile:
    height_cm: float | None = None
    weight_kg: float | None = None
    pad_width_cm: float | None = None     # arm-pad centre to centre (aero bars)
    hood_width_cm: float | None = None    # hood centre to centre (road bars)
    # Tape measurements for the CFD body (0/None = use height-based averages)
    shoulder_width_cm: float | None = None   # outside of shoulder to outside of shoulder
    chest_width_cm: float | None = None      # across the chest under the armpits
    chest_depth_cm: float | None = None      # front to back at the chest
    hip_width_cm: float | None = None        # widest part of hips/glutes
    thigh_circ_cm: float | None = None       # around the thickest part
    calf_circ_cm: float | None = None
    upper_arm_circ_cm: float | None = None   # relaxed, around the biceps
    forearm_circ_cm: float | None = None     # thickest part
    # Ride conditions for watts and speeds
    crr: float = 0.004                       # rolling resistance: 0.004 race tyres, 0.005 training, 0.006 rough
    air_temp_c: float = 20.0
    elevation_m: float = 0.0
    field_cda: float | None = None           # CdA measured on the road (field test), m²

    def ride(self) -> dict:
        from .cfd_results import air_density
        return {"rho": air_density(self.air_temp_c, self.elevation_m), "crr": self.crr,
                "drivetrain": 0.025, "field_cda": self.field_cda}

    def body(self) -> dict:
        """Measurements in metres for the CFD body, only the ones given."""
        keys = ("shoulder_width", "chest_width", "chest_depth", "hip_width",
                "thigh_circ", "calf_circ", "upper_arm_circ", "forearm_circ")
        return {k: getattr(self, f"{k}_cm") / 100 for k in keys if getattr(self, f"{k}_cm")}


def load(path: Path) -> Profile:
    try:
        data = json.loads(Path(path).read_text())
        known = set(Profile.__dataclass_fields__)
        return Profile(**{k: v for k, v in data.items() if k in known})
    except (OSError, ValueError, TypeError):
        return Profile()


def save(p: Profile, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(asdict(p), indent=2))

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


def load(path: Path) -> Profile:
    try:
        return Profile(**json.loads(Path(path).read_text()))
    except (OSError, ValueError, TypeError):
        return Profile()


def save(p: Profile, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(asdict(p), indent=2))

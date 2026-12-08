"""Load fit rules and score measurements against them."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

RULES_DIR = Path(__file__).resolve().parent.parent / "fit_rules"
MODES = {
    "triathlon": RULES_DIR / "tri_tt_ranges.yaml",
    "road": RULES_DIR / "road_ranges.yaml",
    "front": RULES_DIR / "front_ranges.yaml",
}
DEFAULT_RULES = MODES["triathlon"]


@dataclass
class Score:
    metric: str
    label: str
    value: float
    status: str          # "in_target", "acceptable", "too_low", "too_high", "info", "unavailable"
    target: tuple[float, float] | None
    acceptable: tuple[float, float] | None
    confidence: str | None
    advice: str | None
    unit: str = "°"


def load_rules(path: str | Path | None = None, mode: str | None = None) -> dict:
    """Load rules from `path`, or by `mode` ("triathlon" or "road")."""
    with open(path or MODES[mode or "triathlon"]) as f:
        return yaml.safe_load(f)


def load_offsets(path: str | Path | None = None, model: str = "mediapipe") -> dict[str, float]:
    p = Path(path) if path else RULES_DIR / "calibration.yaml"
    if not p.exists():
        return {}
    with open(p) as f:
        data = yaml.safe_load(f) or {}
    section = data.get(model) or data.get("offsets") or {}
    return {k: float(v) for k, v in section.items()}


def measures(rules: dict) -> dict[str, str]:
    return {k: m["measure"] for k, m in rules["metrics"].items()}


def score(rules: dict, values: dict[str, float]) -> list[Score]:
    out = []
    for key, m in rules["metrics"].items():
        if key not in values:
            continue
        v = values[key]
        if v is None or v != v:  # NaN: the joints needed weren't tracked well enough
            out.append(Score(key, m["label"], float("nan"), "unavailable", None, None, None, None, m.get("unit", "°")))
            continue
        if not m.get("scored", True):
            out.append(Score(key, m["label"], v, "info", None, None, None, None, m.get("unit", "°")))
            continue
        lo, hi = m["target"]
        alo, ahi = m["acceptable"]
        advice = None
        if lo <= v <= hi:
            status = "in_target"
        elif alo <= v <= ahi:
            status = "acceptable"
            advice = m["advice"]["too_low" if v < lo else "too_high"]
        else:
            status = "too_low" if v < alo else "too_high"
            advice = m["advice"][status]
        out.append(Score(key, m["label"], v, status, (lo, hi), (alo, ahi), m.get("confidence"), advice,
                         m.get("unit", "°")))
    return out

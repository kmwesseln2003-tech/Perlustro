"""Bike geometry for the CFD model.

Numbers come straight off a manufacturer's geometry chart (stack, reach,
wheelbase, chainstay, BB drop, head angle). Wheels are built as separate
parts so the CFD case can spin them. Spokes are left out: at a laptop mesh
size they can't be resolved, so deep rims or a disc are what show up.

Coordinates as in cfd.py: x = direction of travel, y = rider's left, z = up,
ground at z = 0, bottom bracket at x = 0.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import trimesh
from trimesh import creation


@dataclass
class BikeGeometry:
    stack_mm: float = 520.0          # BB to top of head tube, vertical
    reach_mm: float = 415.0          # BB to top of head tube, horizontal
    head_tube_mm: float = 100.0
    head_angle_deg: float = 73.0
    wheelbase_mm: float = 990.0
    chainstay_mm: float = 405.0
    bb_drop_mm: float = 70.0
    rim_bead_mm: float = 622.0       # 700c
    tyre_width_mm: float = 25.0
    front_rim_depth_mm: float = 50.0
    rear_rim_depth_mm: float = 60.0
    rear_disc: bool = False
    aero_frame: bool = True          # tri/TT tube shapes; off = round road tubes
    bike_weight_kg: float = 9.0

    @property
    def wheel_radius(self) -> float:
        return (self.rim_bead_mm / 2 + self.tyre_width_mm) / 1000

    @property
    def bb_height(self) -> float:
        return self.wheel_radius - self.bb_drop_mm / 1000

    def axles(self) -> tuple[np.ndarray, np.ndarray]:
        R, drop = self.wheel_radius, self.bb_drop_mm / 1000
        rear_x = -float(np.sqrt(max((self.chainstay_mm / 1000) ** 2 - drop**2, 0.0)))
        return np.array([rear_x, 0, R]), np.array([rear_x + self.wheelbase_mm / 1000, 0, R])


def load(path: Path) -> BikeGeometry:
    try:
        data = json.loads(Path(path).read_text())
        known = set(BikeGeometry.__dataclass_fields__)
        return BikeGeometry(**{k: v for k, v in data.items() if k in known})
    except (OSError, ValueError, TypeError):
        return BikeGeometry()


def save(g: BikeGeometry, path: Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(asdict(g), indent=2))


def _frame(rot_z_to: np.ndarray) -> np.ndarray:
    """Rotation whose local z points along `rot_z_to` and local y stays sideways."""
    zh = rot_z_to / np.linalg.norm(rot_z_to)
    yh = np.array([0, 1.0, 0]) - zh * zh[1]
    if np.linalg.norm(yh) < 1e-6:
        yh = np.array([1.0, 0, 0])
    yh /= np.linalg.norm(yh)
    xh = np.cross(yh, zh)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([xh, yh, zh])
    return T


def tube(p, q, width: float, chord: float | None = None) -> trimesh.Trimesh:
    """A frame tube from p to q. chord > width gives an aero (teardrop-ish,
    here elliptical) section, long in the plane of the bike."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    L = float(np.linalg.norm(q - p))
    m = creation.capsule(height=L, radius=width / 2, count=[20, 10])
    if chord and chord > width:
        m.apply_scale([chord / width, 1, 1])
    m.apply_transform(_frame(q - p))
    return m.apply_translation((p + q) / 2)


def _on_axle(m: trimesh.Trimesh, centre) -> trimesh.Trimesh:
    """Turn a z-axis part so its axis is the axle (y) and move it to the hub."""
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return m.apply_translation(centre)


def wheel_mesh(g: BikeGeometry, centre, depth_mm: float, disc: bool = False) -> trimesh.Trimesh:
    from .cfd import _clean_union
    R = g.wheel_radius
    tw = g.tyre_width_mm / 1000
    tyre = creation.torus(major_radius=R - tw / 2, minor_radius=tw / 2, major_sections=96, minor_sections=16)
    rim_out = R - tw * 0.8
    rim_w = max(tw * 1.08, 0.025)
    hub = creation.cylinder(radius=0.025, height=0.10, sections=24)
    if disc:
        body = creation.cylinder(radius=rim_out, height=0.028, sections=96)
        parts = [tyre, body, hub]
    else:
        rim = creation.annulus(r_min=max(rim_out - depth_mm / 1000, 0.05), r_max=rim_out, height=rim_w, sections=96)
        parts = [tyre, rim, hub]
    return _on_axle(_clean_union(parts), centre)


def frame_mesh(g: BikeGeometry, saddle: np.ndarray, hands: dict[str, np.ndarray], elbows: dict[str, np.ndarray],
               aero_bars: bool) -> trimesh.Trimesh:
    """Frame, fork, seat post, saddle and cockpit. `saddle` is the saddle top
    centre, hands/elbows are the rider's wrists and elbows ("near"/"far")."""
    from .cfd import _clean_union
    rear, front = g.axles()
    bb = np.array([0, 0, g.bb_height])
    head_top = bb + np.array([g.reach_mm, 0, g.stack_mm]) / 1000
    a = np.radians(g.head_angle_deg)
    head_bot = head_top + np.array([np.cos(a), 0, -np.sin(a)]) * g.head_tube_mm / 1000
    seat_cluster = bb + (saddle - bb) * 0.62
    s = 1.0 if g.aero_frame else 0.0

    def t(p, q, w, aero_ratio=1.0):
        return tube(p, q, w, w * (1 + (aero_ratio - 1) * s))

    parts = [
        t(head_top, head_bot, 0.040, 1.9),              # head tube
        t(bb, head_bot, 0.038, 2.0),                    # down tube
        t(seat_cluster, head_top, 0.028, 1.8),          # top tube
        t(bb, seat_cluster, 0.032, 2.3),                # seat tube
        t(seat_cluster, saddle - [0, 0, 0.04], 0.026, 2.5),   # seat post
        creation.box(extents=[0.26, 0.13, 0.04]).apply_translation(saddle - [0.0, 0, 0.02]),  # saddle
        creation.cylinder(radius=0.022, height=0.09, sections=24).apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])).apply_translation(bb),  # BB shell
        creation.cylinder(radius=0.105, height=0.006, sections=48).apply_transform(
            trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0])).apply_translation(bb + [0, -0.045, 0]),  # chainring
    ]
    for side in (1, -1):
        off = np.array([0, side * 0.055, 0])
        parts += [
            t(bb + off * 0.5, rear + off, 0.020),                          # chainstay
            t(seat_cluster + off * 0.3, rear + off, 0.016, 1.8),           # seatstay
            t(head_bot + off * 0.6, front + off, 0.026, 1.9),              # fork blade
        ]
    # cockpit: spacers/stem up to the bars, then out to the hands
    bars_c = (hands["near"] + hands["far"]) / 2
    stem_top = np.array([head_top[0] + 0.03, 0, max(head_top[2] + 0.02, min(bars_c[2], (elbows["near"][2] + elbows["far"][2]) / 2) - 0.07)])
    parts.append(t(head_top, stem_top, 0.034, 1.3))
    if aero_bars:
        base_l, base_r = stem_top + [0.02, 0.20, -0.04], stem_top + [0.02, -0.20, -0.04]
        parts.append(t(base_l, base_r, 0.024, 2.2))                        # base bar
        for k in ("near", "far"):
            y = hands[k][1]
            pad = np.array([elbows[k][0] + 0.02, y, elbows[k][2] - 0.06])
            parts.append(t(stem_top + [0, y, 0], pad, 0.03))               # riser to pad
            parts.append(creation.box(extents=[0.12, 0.08, 0.025]).apply_translation(pad + [0, 0, 0.012]))
            parts.append(t(pad, hands[k] - [0, 0, 0.03], 0.024))           # extension
    else:
        for k in ("near", "far"):
            parts.append(t(stem_top, hands[k] - [0, 0, 0.03], 0.026))     # bar out to the hoods
        parts.append(t(hands["near"] - [0.02, 0, 0.05], hands["far"] - [0.02, 0, 0.05], 0.026))
    return _clean_union(parts)

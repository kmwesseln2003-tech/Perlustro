"""Build a rough, watertight rider (and optional simple bike) as an STL for CFD.

This is a *preliminary* shape: body segments are capsules and an ellipsoid
torso sized from standard anthropometric ratios (Winter, Biomechanics and
Motor Control of Human Movement) and posed from your side-view video at the
moment the cranks are level. Good for comparing positions in a quick CFD
run, not for absolute drag numbers.

Coordinates (metres): x = direction of travel, y = rider's left, z = up,
ground at z = 0, bottom bracket at x = 0, z = 0.27.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from trimesh import creation

from .analysis import StrokeAnalysis

BB_HEIGHT = 0.27

# Segment lengths and widths as a fraction of standing height (Winter).
THIGH, SHANK, UPPER_ARM, FOREARM = 0.245, 0.246, 0.186, 0.146
SHOULDER_JOINT_W = 0.21    # distance between shoulder joint centres
HIP_JOINT_HALF = 0.05      # hip joint centre to midline
FOOT_HALF = 0.085          # pedal stance (Q-factor) half width, metres
SHOULDER_W = 0.259         # outer shoulder (biacromial) width
# Radii (fraction of height), rough averages for trained cyclists.
R_THIGH, R_SHANK, R_UARM, R_FARM, R_HEAD, R_NECK = 0.0475, 0.0325, 0.025, 0.021, 0.058, 0.028
TORSO_HALF_WIDTH, TORSO_HALF_DEPTH = 0.095, 0.062


@dataclass
class Pose3D:
    joints: dict[str, np.ndarray]   # name -> (3,) metres
    height_m: float
    body: dict | None = None        # tape measurements in metres (see profile.Profile.body)

    def size(self, key: str, default_ratio: float) -> float:
        """A body size in metres: measured if available, else ratio × height."""
        b = self.body or {}
        circ = {"r_thigh": "thigh_circ", "r_shank": "calf_circ", "r_uarm": "upper_arm_circ",
                "r_farm": "forearm_circ"}
        if key in circ and circ[key] in b:
            return b[circ[key]] / (2 * np.pi)
        half = {"torso_half_width": "chest_width", "torso_half_depth": "chest_depth",
                "hip_half_width": "hip_width"}
        if key in half and half[key] in b:
            return b[half[key]] / 2
        return default_ratio * self.height_m


def _capsule(p, q, r):
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p
    L = float(np.linalg.norm(d))
    if L < 1e-6:
        return creation.icosphere(subdivisions=2, radius=r).apply_translation(p)
    m = creation.capsule(height=L, radius=r, count=[24, 12])
    # capsule is along +z, centred at origin
    z = np.array([0, 0, 1.0])
    T = trimesh.geometry.align_vectors(z, d / L)
    m.apply_transform(T)
    m.apply_translation((p + q) / 2)
    return m


def _ellipsoid(centre, axes, direction):
    """Ellipsoid with semi-axes (length, width, depth): length along `direction`,
    width along the world y (side-to-side) axis."""
    m = creation.icosphere(subdivisions=3, radius=1.0)
    m.apply_scale(axes)
    xh = direction / np.linalg.norm(direction)
    yh = np.array([0, 1.0, 0])
    yh = yh - xh * (xh @ yh)
    yh /= np.linalg.norm(yh)
    zh = np.cross(xh, yh)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([xh, yh, zh])
    m.apply_transform(T)
    m.apply_translation(centre)
    return m


def pose_from_video(a: StrokeAnalysis, height_m: float, crank_deg: float = 0.0,
                    hand_half_width_m: float = 0.10, body: dict | None = None) -> Pose3D:
    """Turn the 2D side-view joints into a 3D pose at a given crank angle.

    crank_deg: 0 = visible foot forward with cranks level, 90 = visible foot at
    the top. The far leg is taken from the frame half a revolution later.
    This is the single-camera version; a multi-camera reconstruction can
    produce the same Pose3D and reuse everything downstream.
    """
    J = a.joints
    bb = J["bottom_bracket"][0]
    pedal = J["pedal"] - bb
    fwd = a.forward
    theta = np.degrees(np.arctan2(-pedal[:, 1], pedal[:, 0] * fwd))

    def nearest(target):
        d = np.abs((theta - target + 180) % 360 - 180)
        return int(np.nanargmin(d))

    i = nearest(crank_deg)
    j = nearest(crank_deg + 180)

    px_thigh = np.nanmedian(np.linalg.norm(J["hip"] - J["knee"], axis=1))
    px_shank = np.nanmedian(np.linalg.norm(J["knee"] - J["ankle"], axis=1))
    scale = (THIGH + SHANK) * height_m / (px_thigh + px_shank)

    def to3(p, y):
        q = (np.asarray(p) - bb) * scale
        return np.array([q[0] * fwd, y, -q[1] + BB_HEIGHT])

    hip_y = HIP_JOINT_HALF * height_m
    lateral = {"hip": hip_y, "knee": hip_y * 1.1, "ankle": FOOT_HALF, "heel": FOOT_HALF, "foot_index": FOOT_HALF}
    out = {}
    for side, frame, sgn in (("near", i, 1), ("far", j, -1)):
        for name, y in lateral.items():
            out[f"{side}_{name}"] = to3(J[name][frame], sgn * y)
    body = body or {}
    if "hip_width" in body:      # joint centres sit roughly a quarter of the way in from the outside
        hip_y = body["hip_width"] * 0.27
        lateral.update(hip=hip_y, knee=hip_y * 1.1)
        for side, frame, sgn in (("near", i, 1), ("far", j, -1)):
            for name in ("hip", "knee"):
                out[f"{side}_{name}"] = to3(J[name][frame], sgn * lateral[name])
    sh_half = (body["shoulder_width"] / 2 - 0.045) if "shoulder_width" in body else SHOULDER_JOINT_W * height_m / 2
    arm = {"shoulder": sh_half, "elbow": hand_half_width_m, "wrist": hand_half_width_m * 0.8}
    for side, sgn in (("near", 1), ("far", -1)):
        for name, y in arm.items():
            out[f"{side}_{name}"] = to3(np.nanmedian(J[name], axis=0), sgn * y)
    return Pose3D(out, height_m, body)


def _clean_union(parts: list[trimesh.Trimesh], tries: int = 6) -> trimesh.Trimesh:
    """Union that survives being written to STL.

    Parts that touch at a tangent can leave pinched edges which become
    non-manifold once vertices are merged by a CFD mesher. Nudging parts by a
    fraction of a millimetre avoids exact tangency; retry until clean.
    """
    rng = np.random.default_rng(0)
    best = None
    for k in range(tries):
        moved = [p.copy().apply_translation(rng.normal(0, 2e-4, 3)) if k else p for p in parts]
        u = trimesh.boolean.union(moved, engine="manifold")
        if _stl_safe(u):
            return u
        best = u
    return best


def _stl_safe(m: trimesh.Trimesh) -> bool:
    t = trimesh.Trimesh(vertices=m.vertices[m.faces].reshape(-1, 3), faces=np.arange(len(m.faces) * 3).reshape(-1, 3),
                        process=False)
    t.merge_vertices(digits_vertex=7)
    return bool(t.is_watertight)


def rider_mesh(p: Pose3D) -> trimesh.Trimesh:
    H = p.height_m
    J = p.joints
    parts = []
    r_thigh, r_shank = p.size("r_thigh", R_THIGH), p.size("r_shank", R_SHANK)
    r_uarm, r_farm = p.size("r_uarm", R_UARM), p.size("r_farm", R_FARM)
    for s in ("near", "far"):
        parts += [
            _capsule(J[f"{s}_hip"], J[f"{s}_knee"], r_thigh),
            _capsule(J[f"{s}_knee"], J[f"{s}_ankle"], r_shank),
            _capsule(J[f"{s}_heel"], J[f"{s}_foot_index"], 0.022 * H),
            _capsule(J[f"{s}_ankle"], J[f"{s}_heel"], 0.022 * H),
            _capsule(J[f"{s}_shoulder"], J[f"{s}_elbow"], r_uarm),
            _capsule(J[f"{s}_elbow"], J[f"{s}_wrist"], r_farm),
        ]
    hip_c = (J["near_hip"] + J["far_hip"]) / 2
    sh_c = (J["near_shoulder"] + J["far_shoulder"]) / 2
    axis = sh_c - hip_c
    L = np.linalg.norm(axis)
    parts.append(_ellipsoid(hip_c + axis * 0.5, [L * 0.56, p.size("torso_half_width", TORSO_HALF_WIDTH),
                                                     p.size("torso_half_depth", TORSO_HALF_DEPTH)],
                            axis))
    # pelvis block linking the hips
    pelvis_r = max(r_thigh * 1.25, p.size("hip_half_width", 0) - abs(J["near_hip"][1]) + r_thigh * 0.3) \
        if (p.body or {}).get("hip_width") else r_thigh * 1.25
    parts.append(_capsule(J["near_hip"], J["far_hip"], pelvis_r))
    # neck and head, ahead of the shoulders along the torso line
    u = axis / L
    neck = sh_c + u * 0.05 * H
    head = sh_c + u * 0.11 * H + np.array([0, 0, 0.01 * H])
    parts.append(_capsule(sh_c, neck, R_NECK * H))
    parts.append(creation.icosphere(subdivisions=3, radius=R_HEAD * H).apply_translation(head))
    return _clean_union(parts)


def bike_mesh(p: Pose3D) -> trimesh.Trimesh:
    """Very simple bike: wheels, frame tubes, seat post and aero bars/cockpit."""
    J = p.joints
    R_WHEEL, TUBE = 0.335, 0.018
    bb = np.array([0, 0, BB_HEIGHT])
    rear = np.array([-0.41, 0, R_WHEEL])
    front = np.array([0.60, 0, R_WHEEL])
    hip_c = (J["near_hip"] + J["far_hip"]) / 2
    saddle = hip_c - np.array([0, 0, 0.09])
    hands = (J["near_wrist"] + J["far_wrist"]) / 2
    elbows = (J["near_elbow"] + J["far_elbow"]) / 2
    head_top = np.array([front[0] - 0.10, 0, min(elbows[2] - 0.06, hands[2])])
    head_bot = head_top + (front - head_top) * 0.35
    parts = []
    for c in (rear, front):
        w = creation.cylinder(radius=R_WHEEL, height=0.025, sections=48)
        w.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
        parts.append(w.apply_translation(c))
    for a, b, r in [(bb, saddle, TUBE), (bb, head_bot, TUBE * 1.3), (saddle, head_top, TUBE),
                    (head_top, head_bot, TUBE * 1.2), (head_bot, front, TUBE), (bb, rear, TUBE * 0.8),
                    (saddle, rear, TUBE * 0.7)]:
        parts.append(_capsule(a, b, r))
    # cockpit: stem/bar to the hands, pads under the elbows
    for s in ("near", "far"):
        parts.append(_capsule(head_top, J[f"{s}_wrist"] - np.array([0, 0, 0.03]), 0.012))
    saddle_box = creation.box(extents=[0.26, 0.12, 0.04]).apply_translation(saddle + [0.0, 0, -0.01])
    parts.append(saddle_box)
    return _clean_union(parts)


def export(a: StrokeAnalysis, height_m: float, out_dir: Path, crank_deg: float = 0.0,
           hand_half_width_m: float = 0.10, body: dict | None = None) -> dict[str, Path]:
    """hand_half_width_m: half the arm-pad (aero) or hood (road) centre-to-centre width."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    pose = pose_from_video(a, height_m, crank_deg, hand_half_width_m, body)
    rider = rider_mesh(pose)
    rider_bike = _clean_union([rider, bike_mesh(pose)])
    paths = {"rider": out_dir / "rider.stl", "rider_bike": out_dir / "rider_bike.stl"}
    _write_stl(rider, paths["rider"], "perlustro_rider")
    _write_stl(rider_bike, paths["rider_bike"], "perlustro_rider_bike")
    (out_dir / "README.txt").write_text(f"""Perlustro preliminary CFD geometry
Units: metres. x = direction of travel, y = rider's left, z = up.
Ground plane at z = 0. Bottom bracket at x = 0, z = {BB_HEIGHT}.
Rider height used for scaling: {height_m:.2f} m. Measured body sizes used (tape or video outline): {", ".join(sorted(body)) if body else "none (height-based averages)"}. Crank angle {crank_deg:.0f} deg
(0 = visible foot forward, cranks level; 90 = visible foot at the top).

rider.stl       rider only, watertight, ASCII STL, {len(rider.faces)} faces
rider_bike.stl  rider + simplified bike (no spokes, no drivetrain), watertight

Rider frontal area of this shape (projected on the y-z plane): {projected_area(rider):.3f} m²
This is a rough body made of capsules and an ellipsoid torso, posed from
your video. Use it to compare positions, not for absolute drag.
Suggested inlet speed 11.1 m/s (40 km/h), air density 1.2 kg/m³.
""")
    return paths


def _write_stl(mesh: trimesh.Trimesh, path: Path, name: str) -> None:
    """ASCII STL with full precision, so near-touching surfaces stay separate
    (binary STL's 32-bit floats can merge them and break watertightness)."""
    v = mesh.vertices[mesh.faces]
    n = mesh.face_normals
    with open(path, "w") as f:
        f.write(f"solid {name}\n")
        for (a, b, c), nn in zip(v, n):
            f.write(f" facet normal {nn[0]:.9e} {nn[1]:.9e} {nn[2]:.9e}\n  outer loop\n")
            for p in (a, b, c):
                f.write(f"   vertex {p[0]:.12e} {p[1]:.12e} {p[2]:.12e}\n")
            f.write("  endloop\n endfacet\n")
        f.write(f"endsolid {name}\n")


def projected_area(mesh: trimesh.Trimesh, res: float = 0.002) -> float:
    """Frontal area (m²): rasterise the mesh's shadow seen along the x axis."""
    import cv2
    yz = mesh.vertices[:, 1:]
    lo = yz.min(axis=0)
    size = np.ceil((yz.max(axis=0) - lo) / res).astype(int) + 2
    img = np.zeros((size[1], size[0]), np.uint8)
    tri = ((yz[mesh.faces] - lo) / res).round().astype(np.int32)
    for t in tri:
        cv2.fillConvexPoly(img, t, 1)
    return float(img.sum() * res * res)

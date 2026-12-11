"""Use a 3D scan of the rider on the bike (phone app: Scaniverse, Polycam, ...)
in the CFD case in place of the modelled body.

    python -m perlustro.scan scan.obj geometry_dir out_dir

geometry_dir is a folder cfd.export wrote for the same position (it gives the
wheels, bike and a rough rider to line the scan up with). out_dir gets the same
files (rider.stl, frame.stl, wheel_*.stl, parts.json) with the rider and frame
taken from the scan, ready for openfoam.write_case, plus scan_preview.png.

Steps:
1. Load OBJ/PLY/GLB/STL. Fix units (mm/cm scans) and find the floor (largest
   flat plane) to stand the scan upright with the floor at z = 0.
2. Point it along +x: the long axis of rider + bike, the head end forward.
3. Line it up with the modelled rider and bike (a small ICP: shift and turn
   about the vertical only, since the floor fixes the rest).
4. Turn the scan into a solid on a 5 mm voxel grid, which also fills scan
   holes, and cut away the floor, the trainer and the real wheels (the model's
   spinning wheels replace them). Keep the largest connected piece.
5. Back to a smooth surface (marching cubes), split into rider / frame by
   which modelled part each bit is nearest to, so drag is still split by part.
"""
from __future__ import annotations

import json
import shutil
import sys
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np


@dataclass
class Nudge:
    """Manual corrections after the automatic line-up (metres, degrees)."""
    dx: float = 0.0
    dy: float = 0.0
    dz: float = 0.0
    yaw_deg: float = 0.0
    flip: bool = False                 # rider faces the wrong way
    low_keep: float = 0.045            # below the hubs, keep scan only this close to the model legs
    low_keep_frame: float = 0.03       # ... and this close to the model frame (trainer hugs the stays)
    floor_cut: float = 0.02            # remove everything this close to the floor
    pitch: float = 0.005               # voxel size


POINT_EXT = (".xyz", ".txt", ".dat", ".csv", ".pts", ".asc")


def _read_point_text(path: Path, max_points: int) -> np.ndarray:
    """x y z per line (more columns are ignored). Header lines (Tecplot
    TITLE/VARIABLES/ZONE, comments) are skipped."""
    rows = []
    with open(path, "r", errors="ignore") as f:
        for line in f:
            parts = line.replace(",", " ").replace(";", " ").split()
            if len(parts) < 3:
                continue
            try:
                rows.append((float(parts[0]), float(parts[1]), float(parts[2])))
            except ValueError:
                continue
    pts = np.asarray(rows, float)
    if len(pts) == 0:
        raise ValueError(f"No x y z points found in {path}.")
    return pts


def load_points(path: Path, pitch: float = 0.005, max_points: int = 6_000_000) -> tuple[np.ndarray, str]:
    """Dense points on the scan surface, in metres. Meshes (OBJ, PLY, GLB, STL)
    are sampled; point clouds (PLY without faces, XYZ/TXT/DAT) are used as is."""
    import trimesh
    path = Path(path)
    if path.suffix.lower() in POINT_EXT:
        pts, kind = _read_point_text(path, max_points), "points"
    else:
        m = trimesh.load(str(path), process=False)
        if isinstance(m, trimesh.Scene):
            m = m.to_geometry() if hasattr(m, "to_geometry") else m.dump(concatenate=True)
        if isinstance(m, trimesh.Trimesh) and len(m.faces):
            kind = "mesh"
            ext = float(np.max(m.extents))
            k = 0.001 if ext > 50 else 0.01 if ext > 5 else 1.0
            n = int(min(max_points, m.area * k * k / (pitch * pitch) * 6))
            pts = np.asarray(trimesh.sample.sample_surface(m, max(n, 50000), seed=0)[0])
        elif hasattr(m, "vertices") and len(m.vertices):
            pts, kind = np.asarray(m.vertices, float), "points"
        else:
            raise ValueError(f"{path.name} has no surface or points in it. Export as OBJ, PLY, GLB or STL.")
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    if len(pts) > max_points:
        pts = pts[np.random.default_rng(0).choice(len(pts), max_points, replace=False)]
    ext = float(np.max(np.ptp(pts, axis=0)))
    if ext > 50:        # millimetres
        pts = pts * 0.001
    elif ext > 5:       # centimetres
        pts = pts * 0.01
    return pts, kind


def _sub(pts: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    if len(pts) <= n:
        return pts
    return pts[np.random.default_rng(seed).choice(len(pts), n, replace=False)]


def _guess_up(pts: np.ndarray) -> np.ndarray:
    """No floor in the scan: the lowest points are the two tyres, which lie in
    a line about a wheelbase long and only a tyre wide. Try each axis."""
    best, best_score = np.array([0.0, 0, 1]), -np.inf
    for ax in range(3):
        for sgn in (1, -1):
            h = pts[:, ax] * sgn
            bot = pts[h < np.percentile(h, 2)]
            ext = sorted(np.ptp(bot[:, o]) for o in range(3) if o != ax)
            score = (ext[1] / (ext[0] + 0.01)) if ext[1] > 0.7 else -1.0
            if score > best_score:
                best = np.zeros(3)
                best[ax] = sgn
                best_score = score
    return best


def _surface_points(m, n: int = 60000, seed: int = 0) -> np.ndarray:
    import trimesh
    pts, _ = trimesh.sample.sample_surface(m, n, seed=seed)
    return np.asarray(pts)


def floor_plane(pts: np.ndarray, iters: int = 400, tol: float = 0.01, seed: int = 0):
    """RANSAC: the plane with the most points on it. Returns (normal, d) with
    normal·p + d = 0 and the normal pointing to where most of the scan is."""
    rng = np.random.default_rng(seed)
    best, best_n = None, -1
    for _ in range(iters):
        a, b, c = pts[rng.choice(len(pts), 3, replace=False)]
        n = np.cross(b - a, c - a)
        if np.linalg.norm(n) < 1e-9:
            continue
        n /= np.linalg.norm(n)
        d = -n @ a
        cnt = int((np.abs(pts @ n + d) < tol).sum())
        if cnt > best_n:
            best, best_n = (n, d), cnt
    n, d = best
    on = np.abs(pts @ n + d) < tol
    # refine with a least-squares fit to the inliers
    c = pts[on].mean(0)
    _, _, vt = np.linalg.svd(pts[on] - c, full_matrices=False)
    n = vt[2] / np.linalg.norm(vt[2])
    d = -n @ c
    if np.median(pts @ n + d) < 0:
        n, d = -n, -d
    return n, d, float(on.mean())


def _rot_to(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Rotation matrix taking unit vector a onto unit vector b."""
    v = np.cross(a, b)
    c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([1.0, -1.0, -1.0])
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx / (1 + c)


def _rz(deg: float) -> np.ndarray:
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])


def upright(pts: np.ndarray, floor_found_min: float = 0.03):
    """Stand the scan on the floor (z up, floor at z = 0) and point it along +x."""
    sp = _sub(pts, 60000)
    n, d, frac = floor_plane(sp)
    # a floor has the whole scan on one side of it (a disc wheel or a flat wall doesn't)
    found = frac >= floor_found_min and float(np.mean(sp @ n + d < -0.03)) < 0.01
    if not found:
        n = _guess_up(sp)
    R = _rot_to(n, np.array([0.0, 0, 1]))
    pts = pts @ R.T
    sp = _sub(pts, 60000)
    if found:
        pts = pts + [0, 0, d]
    else:   # no floor: lowest tyre point sits on the road
        pts = pts - [0, 0, np.percentile(sp[:, 2], 0.05)]
    sp = _sub(pts, 60000)
    body = sp[sp[:, 2] > 0.25]            # leave out floor and trainer
    xy = body[:, :2] - body[:, :2].mean(0)
    _, _, vt = np.linalg.svd(xy, full_matrices=False)
    ang = np.degrees(np.arctan2(vt[0][1], vt[0][0]))
    pts = pts @ _rz(-ang).T
    sp = _sub(pts, 60000)
    body = sp[sp[:, 2] > 0.25]
    top = body[body[:, 2] > np.percentile(body[:, 2], 95)]
    if top[:, 0].mean() < body[:, 0].mean():   # head end should be forward (+x)
        pts = pts @ _rz(180).T
    return pts, bool(found)


def _h(R: np.ndarray, t=(0, 0, 0)) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = t
    return T


def icp_yaw(src: np.ndarray, dst: np.ndarray, iters: int = 40, trim: float = 0.8):
    """Line src points up with dst points: rotate about z and shift (x, y, z).
    Trimmed, so scan bits the model doesn't have (shoes, bottles) don't pull it."""
    from scipy.spatial import cKDTree
    tree = cKDTree(dst)
    R, t = np.eye(3), dst.mean(0) - src.mean(0)
    t[2] = 0.0
    for _ in range(iters):
        cur = src @ R.T + t
        dist, idx = tree.query(cur, workers=-1)
        keep = dist <= np.quantile(dist, trim)
        a, b = cur[keep], dst[idx[keep]]
        ca, cb = a.mean(0), b.mean(0)
        H = (a - ca)[:, :2].T @ (b - cb)[:, :2]
        U, _, Vt = np.linalg.svd(H)
        r2 = Vt.T @ U.T
        if np.linalg.det(r2) < 0:
            Vt[1] *= -1
            r2 = Vt.T @ U.T
        dR = np.eye(3)
        dR[:2, :2] = r2
        R = dR @ R
        t = dR @ (t - ca) + cb
        t = t + 0  # z shift kept: floor-based height can be a few cm off on risers
    cur = src @ R.T + t
    dist, _ = tree.query(cur, workers=-1)
    return R, t, float(np.median(dist))


def solidify(pts: np.ndarray, geom_meta: dict, nudge: Nudge, model_pts: tuple | None = None):
    """Voxel solid of the scan with floor, trainer and wheels cut away."""
    from scipy import ndimage
    p = nudge.pitch
    # only the space around the bike: the scan's floor can be metres wide
    R = float(geom_meta["wheel_radius"])
    hubs = geom_meta["hubs"]
    hx = [h[0] for h in hubs.values()]
    box_lo = np.array([min(hx) - R - 0.25, -0.6, 0.0])
    box_hi = np.array([max(hx) + R + 0.35, 0.6, 2.3])
    lo = np.maximum(pts.min(0) - 4 * p, box_lo)
    hi = np.minimum(pts.max(0) + 4 * p, box_hi)
    lo[2] = 0.0
    dims = np.ceil((hi - lo) / p).astype(int) + 1
    pts = pts[np.all((pts >= lo) & (pts <= hi), axis=1)]
    ijk = np.floor((pts - lo) / p).astype(int)
    ok = np.all((ijk >= 0) & (ijk < dims), axis=1)
    vox = np.zeros(dims, bool)
    vox[tuple(ijk[ok].T)] = True
    r = 2   # close gaps up to 2 voxels, then fill the inside
    st = ndimage.generate_binary_structure(3, 1)
    vox = ndimage.binary_dilation(vox, st, iterations=r)
    vox = ndimage.binary_fill_holes(vox)
    vox = ndimage.binary_erosion(vox, st, iterations=r)
    # coordinates of voxel centres
    xs = lo[0] + np.arange(dims[0]) * p
    ys = lo[1] + np.arange(dims[1]) * p
    zs = lo[2] + np.arange(dims[2]) * p
    X, Y, Z = xs[:, None, None], ys[None, :, None], zs[None, None, :]
    cut = np.broadcast_to(Z < nudge.floor_cut, dims).copy()
    for name, half in (("wheel_front", 0.03), ("wheel_rear", 0.03)):
        hx, _, hz = hubs[name]
        cut |= ((X - hx) ** 2 + (Z - hz) ** 2 < (R + 0.015) ** 2) & (np.abs(Y) < half)
    vox &= ~cut
    # Trainer, riser block, bottles on the floor: low down, keep only what is near
    # the modelled bike and legs (shoes, cranks, chainstays); drop the rest.
    if model_pts is not None:
        from scipy.spatial import cKDTree
        low_z = max(h[2] for h in hubs.values()) + 0.08
        cand = np.argwhere(vox[:, :, : int(low_z / p) + 1])
        xyz = lo + cand * p
        rider_pts, frame_pts = model_pts
        dr, _ = cKDTree(rider_pts).query(xyz, workers=-1, distance_upper_bound=nudge.low_keep + 0.01)
        df, _ = cKDTree(frame_pts).query(xyz, workers=-1, distance_upper_bound=nudge.low_keep_frame + 0.01)
        far = cand[(dr > nudge.low_keep) & (df > nudge.low_keep_frame)]
        vox[tuple(far.T)] = False
    lab, n = ndimage.label(vox, st)
    if n == 0:
        raise ValueError("Nothing left of the scan after cutting floor, trainer and wheels.")
    sizes = ndimage.sum(vox, lab, range(1, n + 1))
    vox = lab == (1 + int(np.argmax(sizes)))
    return vox, lo, p


def surface_from_voxels(vox: np.ndarray, lo: np.ndarray, p: float, target_faces: int = 250000):
    import pyvista as pv
    import trimesh
    g = pv.ImageData(dimensions=np.array(vox.shape) + 2, spacing=(p, p, p), origin=tuple(lo - p))
    padded = np.pad(vox, 1).astype(np.float32)
    g.point_data["v"] = padded.ravel(order="F")
    s = g.contour([0.5], scalars="v").triangulate().clean()
    s = s.smooth_taubin(n_iter=30, pass_band=0.1)
    if s.n_cells > target_faces:
        s = s.decimate(1 - target_faces / s.n_cells)
    f = s.faces.reshape(-1, 4)[:, 1:]
    return trimesh.Trimesh(np.asarray(s.points), f, process=True)


def split_parts(m, model_rider, model_frame):
    """Give each face to the modelled part it is closest to."""
    from scipy.spatial import cKDTree
    import trimesh
    rp, fp = _surface_points(model_rider, 40000, 1), _surface_points(model_frame, 40000, 2)
    c = m.triangles_center
    dr, _ = cKDTree(rp).query(c, workers=-1)
    df, _ = cKDTree(fp).query(c, workers=-1)
    is_frame = df < dr * 0.8      # in doubt, it's rider
    # keep the split tidy: a face takes the majority label of its neighbours, twice
    adj = m.face_adjacency
    for _ in range(2):
        votes = np.zeros(len(c))
        cnt = np.zeros(len(c))
        np.add.at(votes, adj[:, 0], is_frame[adj[:, 1]])
        np.add.at(votes, adj[:, 1], is_frame[adj[:, 0]])
        np.add.at(cnt, adj[:, 0], 1)
        np.add.at(cnt, adj[:, 1], 1)
        is_frame = np.where(cnt > 0, votes / np.maximum(cnt, 1) > 0.5, is_frame)
    rider = m.submesh([np.where(~is_frame)[0]], append=True)
    frame = m.submesh([np.where(is_frame)[0]], append=True) if is_frame.any() else None
    return rider, frame


def preview(scan_pts: np.ndarray, model_pts: np.ndarray, meta: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 3, figsize=(15, 5), gridspec_kw={"width_ratios": [2.2, 1, 2.2]})
    for ax, (i, j, name) in zip(axs, ((0, 2, "Side"), (1, 2, "Front"), (0, 1, "Top"))):
        ax.scatter(scan_pts[:, i], scan_pts[:, j], s=0.3, c="#555", alpha=0.35, label="your scan")
        ax.scatter(model_pts[:, i], model_pts[:, j], s=0.3, c="#e4572e", alpha=0.25, label="video model")
        R = meta["wheel_radius"]
        if j == 2 and i == 0:
            for h in meta["hubs"].values():
                ax.add_patch(plt.Circle((h[0], h[2]), R, fill=False, color="#1f77b4", lw=1))
        ax.set_aspect("equal")
        ax.set_title(name)
        ax.axhline(0, color="#999", lw=0.8) if j == 2 else None
    axs[0].legend(markerscale=20, loc="upper left")
    fig.suptitle("Scan lined up with the bike (grey = scan, red = video model, blue = model wheels)")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return path


def prepare(scan_path: Path, geometry_dir: Path, out_dir: Path, nudge: Nudge | None = None) -> dict:
    import trimesh
    from .cfd import _write_stl, projected_area
    nudge = nudge or Nudge()
    geometry_dir, out_dir = Path(geometry_dir), Path(out_dir)
    meta = json.loads((geometry_dir / "parts.json").read_text())
    model_rider = trimesh.load(geometry_dir / "rider.stl")
    model_frame = trimesh.load(geometry_dir / "frame.stl")

    pts, kind = load_points(scan_path, nudge.pitch)
    pts, floor_found = upright(pts)
    if nudge.flip:
        pts = pts @ _rz(180).T
    sp = _sub(pts, 40000)
    src = sp[sp[:, 2] > 0.3]           # above the trainer
    dst = np.vstack([_surface_points(model_rider, 30000), _surface_points(model_frame, 10000)])
    dst = dst[dst[:, 2] > 0.3]
    R, t, err = icp_yaw(src, dst)
    pts = pts @ R.T + t
    pts = pts @ _rz(nudge.yaw_deg).T + [nudge.dx, nudge.dy, nudge.dz]
    near = (_surface_points(model_rider, 150000, 3), _surface_points(model_frame, 80000, 4))
    vox, lo, p = solidify(pts, meta, nudge, near)
    solid = surface_from_voxels(vox, lo, p)
    rider, frame = split_parts(solid, model_rider, model_frame)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_stl(rider, out_dir / "rider.stl", "rider")
    if frame is not None and len(frame.faces) > 50:
        _write_stl(frame, out_dir / "frame.stl", "frame")
    else:   # all of it went to the rider: keep the model frame so the case still has the patch
        shutil.copy(geometry_dir / "frame.stl", out_dir / "frame.stl")
    for w in ("wheel_front", "wheel_rear"):
        shutil.copy(geometry_dir / f"{w}.stl", out_dir / f"{w}.stl")
    wheels = [trimesh.load(geometry_dir / f"{w}.stl") for w in ("wheel_front", "wheel_rear")]
    total = trimesh.util.concatenate([solid, *wheels])
    _write_stl(total, out_dir / "rider_bike.stl", "perlustro_scan_bike")
    info = {"file": Path(scan_path).name, "kind": kind, "points": int(len(pts)), "floor_found": floor_found, "fit_error_m": err,
            "faces": int(len(solid.faces)), "watertight": bool(solid.is_watertight),
            "nudge": asdict(nudge), "height_top_m": float(solid.bounds[1][2])}
    new_meta = {**meta, "rider_frontal_area": projected_area(rider),
                "total_frontal_area": projected_area(total), "scan": info}
    (out_dir / "parts.json").write_text(json.dumps(new_meta, indent=2))
    (out_dir / "README.txt").write_text(
        f"Perlustro CFD geometry from a 3D scan ({info['file']}).\n"
        "rider.stl and frame.stl are the scan (split by nearest modelled part); wheels are the model's\n"
        f"spinning wheels. Scan lined up with the video model to {err * 1000:.0f} mm (median).\n"
        f"Frontal area rider + bike {new_meta['total_frontal_area']:.3f} m².\n")
    preview(_surface_points(solid, 30000), dst, meta, out_dir / "scan_preview.png")
    return {"dir": str(out_dir), **info, "frontal_area": new_meta["total_frontal_area"],
            "model_frontal_area": meta["total_frontal_area"]}


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit("usage: python -m perlustro.scan scan.obj geometry_dir out_dir")
    print(json.dumps(prepare(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])), indent=1))

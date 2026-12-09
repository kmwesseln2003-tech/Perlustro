"""3D flow pictures of a finished OpenFOAM case: streamlines around the rider,
coloured by air speed, over the bike and rider coloured by surface pressure.

    python -m perlustro.flow3d path/to/openfoam_case

writes results/3d/*.png (four camera angles) and results/3d/flow3d.html, an
interactive view you can spin in the browser. Needs pyvista, scipy and plotly.

OpenFOAM meshes from snappyHexMesh are polyhedral, and VTK's streamline tracer
steps straight through the body on them. So the velocity is first resampled onto
an even grid around the bike (blank inside solids), and streamlines are traced
on that.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PARTS = ("rider", "frame", "wheel_front", "wheel_rear")
VIEWS = {   # camera position, focal point; the bike faces +x, air flows towards -x
    "front_quarter": [(2.4, -2.7, 1.7), (-0.2, 0, 0.7), (0, 0, 1)],
    "side": [(-0.4, -4.2, 0.9), (-0.4, 0, 0.8), (0, 0, 1)],
    "top": [(-0.6, 0.0, 4.3), (-0.6, 0, 0.6), (0, 1, 0)],
    "rear_quarter": [(-3.4, -2.4, 1.8), (0.0, 0, 0.7), (0, 0, 1)],
}


def _case_reader(case: Path):
    import pyvista as pv
    foam = case / "rider.foam"
    if not foam.exists():
        foam.write_text("")
    rd = pv.OpenFOAMReader(str(foam))
    times = [t for t in rd.time_values if t > 0]
    if not times:
        raise RuntimeError(f"No results in {case}: run the case first.")
    rd.set_active_time_value(times[-1])
    return rd


def load(case: Path, spacing: float = 0.012):
    """Return (surfaces dict with Cp, gridded velocity ImageData, ride speed m/s)."""
    import pyvista as pv
    from scipy.spatial import cKDTree

    case = Path(case)
    info = json.loads((case / "case_info.json").read_text())
    u0 = float(info["speed_ms"])
    q = 0.5 * u0**2   # simpleFoam pressure is kinematic (p/rho)

    rd = _case_reader(case)
    rd.disable_all_patch_arrays()
    for p in PARTS:
        if f"patch/{p}" in rd.patch_array_names:
            rd.enable_patch_array(f"patch/{p}")
    bd = rd.read()["boundary"]
    surfaces = {}
    for k in bd.keys():
        s = bd[k].extract_surface(algorithm=None).triangulate()
        if "p" not in s.point_data:
            s = s.cell_data_to_point_data()
        s["Cp"] = np.asarray(s.point_data["p"]) / q
        surfaces[k] = s

    rd = _case_reader(case)
    rd.disable_all_patch_arrays()
    rd.enable_patch_array("internalMesh")
    vol = rd.read()["internalMesh"]
    lo = np.min([s.bounds[0::2] for s in surfaces.values()], axis=0)
    hi = np.max([s.bounds[1::2] for s in surfaces.values()], axis=0)
    b = [lo[0] - 2.2, hi[0] + 0.5, lo[1] - 0.35, hi[1] + 0.35, 0.0, hi[2] + 0.35]
    sub = vol.extract_cells(vol.find_cells_within_bounds(
        [b[0] - .1, b[1] + .1, b[2] - .1, b[3] + .1, b[4], b[5] + .1]))
    centres = sub.cell_centers().points
    U = np.asarray(sub.cell_data["U"])
    h = np.cbrt(np.abs(sub.compute_cell_sizes(length=False, area=False)["Volume"]))
    tree = cKDTree(centres)
    dims = [int((b[2 * i + 1] - b[2 * i]) / spacing) + 1 for i in range(3)]
    grid = pv.ImageData(dimensions=dims, spacing=(spacing,) * 3, origin=(b[0], b[2], b[4]))
    dist, idx = tree.query(grid.points, k=4, workers=-1)
    w = 1 / (dist + 1e-4)
    ug = (U[idx] * w[..., None]).sum(1) / w.sum(1)[:, None]
    ug[dist[:, 0] > 0.9 * h[idx[:, 0]]] = 0   # far from every cell centre: inside a solid
    grid["U"] = ug.astype(np.float32)
    return surfaces, grid, u0


def streamlines(grid, u0: float, surfaces, ny: int = 9, nz: int = 18):
    """Trace streamlines from a rake just upstream of the bike."""
    import pyvista as pv
    lo = np.min([s.bounds[0::2] for s in surfaces.values()], axis=0)
    hi = np.max([s.bounds[1::2] for s in surfaces.values()], axis=0)
    y = np.linspace(lo[1] - 0.02, hi[1] + 0.02, ny)
    z = np.linspace(0.08, hi[2] + 0.02, nz)
    Y, Z = np.meshgrid(y, z)
    seeds = pv.PolyData(np.c_[np.full(Y.size, hi[0] + 0.35), Y.ravel(), Z.ravel()])
    sl = grid.streamlines_from_source(seeds, vectors="U", integration_direction="forward",
                                      max_length=6.0, max_steps=5000, terminal_speed=0.3)
    sl["speed"] = np.linalg.norm(sl["U"], axis=1) / u0
    return sl


def render_png(surfaces, sl, out_dir: Path, title: str = "") -> list[Path]:
    import pyvista as pv
    pv.OFF_SCREEN = True
    out_dir.mkdir(parents=True, exist_ok=True)
    lo = np.min([s.bounds[0::2] for s in surfaces.values()], axis=0)
    hi = np.max([s.bounds[1::2] for s in surfaces.values()], axis=0)
    paths = []
    tubes = sl.tube(radius=0.0035)
    for name, cam in VIEWS.items():
        pl = pv.Plotter(window_size=(1600, 1000), off_screen=True)
        pl.set_background("white")
        for k, s in surfaces.items():
            pl.add_mesh(s, scalars="Cp", cmap="coolwarm", clim=[-1, 1], smooth_shading=True,
                        show_scalar_bar=(k == "rider"),
                        scalar_bar_args=dict(title="Surface pressure (Cp)\n", color="black", vertical=True,
                                             position_x=0.89, position_y=0.08, height=0.35, width=0.03,
                                             title_font_size=18, label_font_size=15, fmt="%.1f"))
        # from the side, the near-side lines hide the rider: show the centre-line ones only
        t = tubes.clip_box([-50, 50, -0.07, 0.07, -50, 50], invert=False) if name == "side" else tubes
        pl.add_mesh(t, scalars="speed", cmap="turbo", clim=[0.2, 1.2],
                    scalar_bar_args=dict(title="Air speed / ride speed\n", color="black", vertical=True,
                                         position_x=0.89, position_y=0.55, height=0.35, width=0.03,
                                         title_font_size=18, label_font_size=15, fmt="%.1f"))
        pl.add_mesh(pv.Plane(center=((lo[0] + hi[0]) / 2 - 1.0, 0, -0.001), direction=(0, 0, 1),
                             i_size=hi[0] - lo[0] + 3.0, j_size=2.0), color="#d8d8d8")
        if title:
            pl.add_text(title, position="upper_left", font_size=11, color="black")
        pl.camera_position = cam
        p = out_dir / f"flow3d_{name}.png"
        pl.screenshot(str(p))
        pl.close()
        paths.append(p)
    return paths


def render_html(surfaces, sl, out_path: Path, title: str = "", max_faces: int = 60000) -> Path:
    """Self-contained interactive page (plotly), spin it with the mouse."""
    import plotly.graph_objects as go
    traces = []
    total = sum(s.n_cells for s in surfaces.values())
    for k, s in surfaces.items():
        frac = min(1.0, max_faces / max(total, 1))
        if frac < 0.95:
            s = s.decimate_pro(1 - frac, preserve_topology=True)
        f = s.faces.reshape(-1, 4)[:, 1:]
        p = s.points
        traces.append(go.Mesh3d(x=p[:, 0], y=p[:, 1], z=p[:, 2], i=f[:, 0], j=f[:, 1], k=f[:, 2],
                                intensity=s["Cp"], colorscale="RdBu_r", cmin=-1, cmax=1, name=k.replace("_", " "),
                                showscale=(k == "rider"), flatshading=False,
                                colorbar=dict(title="Surface<br>pressure Cp", x=0.0, len=0.45, y=0.25),
                                lighting=dict(ambient=0.7, diffuse=0.6, specular=0.15), hoverinfo="name"))
    # streamlines as one line trace with gaps between lines
    xs, ys, zs, cs = [], [], [], []
    lines = sl.lines
    i = 0
    while i < len(lines):
        n = lines[i]
        ids = lines[i + 1:i + 1 + n][::3]
        pts = sl.points[ids]
        xs += list(pts[:, 0]) + [None]
        ys += list(pts[:, 1]) + [None]
        zs += list(pts[:, 2]) + [None]
        cs += list(sl["speed"][ids]) + [None]
        i += n + 1
    cs = [c if c is not None else 0 for c in cs]
    traces.append(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name="streamlines", hoverinfo="skip",
                               line=dict(color=cs, colorscale="Turbo", cmin=0.2, cmax=1.2, width=3,
                                         colorbar=dict(title="Air speed /<br>ride speed", x=0.0, len=0.45,
                                                       y=0.75))))
    fig = go.Figure(traces)
    fig.update_layout(title=title or "Perlustro 3D flow", scene=dict(
        aspectmode="data", xaxis_visible=False, yaxis_visible=False, zaxis_visible=False,
        camera=dict(eye=dict(x=1.1, y=-1.3, z=0.6))), margin=dict(l=0, r=0, t=40, b=0), showlegend=False,
        paper_bgcolor="white")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_html(str(out_path), include_plotlyjs=True, full_html=True)
    return out_path


def make(case: Path, html: bool = True) -> dict:
    case = Path(case)
    surfaces, grid, u0 = load(case)
    sl = streamlines(grid, u0, surfaces)
    out = case / "results" / "3d"
    title = f"{u0 * 3.6:.0f} km/h ({u0 * 2.23694:.1f} mph)"
    pngs = render_png(surfaces, sl, out, title)
    res = {"pngs": [str(p) for p in pngs]}
    if html:
        res["html"] = str(render_html(surfaces, sl, out / "flow3d.html", "Perlustro 3D flow, " + title))
    return res


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit("usage: python -m perlustro.flow3d path/to/openfoam_case [more cases]")
    for c in sys.argv[1:]:
        print(json.dumps(make(Path(c)), indent=1))

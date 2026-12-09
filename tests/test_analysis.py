"""Tests using a synthetic rider whose joint angles are known exactly."""

import numpy as np
import pytest

from perlustro import analysis, rules
from perlustro.geometry import angle_at, fit_circle, tilt_from_vertical
from perlustro.pose import LANDMARKS, PoseTrack

THIGH, SHIN, CRANK = 420.0, 420.0, 170.0
HIP = np.array([500.0, 400.0])
BB = np.array([420.0, 1080.0])  # rider faces image-left: BB is forward of the hip


def _knee(hip, ankle, forward):
    """Two-link inverse kinematics: knee position given hip and ankle."""
    d = ankle - hip
    L = np.linalg.norm(d)
    a = (THIGH**2 - SHIN**2 + L**2) / (2 * L)
    h = np.sqrt(max(THIGH**2 - a**2, 0))
    mid = hip + a * d / L
    perp = np.array([-d[1], d[0]]) / L
    k1, k2 = mid + h * perp, mid - h * perp
    # knee points towards the front of the bike
    return k1 if (k1[0] - hip[0]) * forward > (k2[0] - hip[0]) * forward else k2


def synthetic_track(revs=5, fps=30.0, rpm=90.0, forward=-1):
    n = int(revs * 60 / rpm * fps)
    t = np.arange(n) / fps
    theta = 2 * np.pi * rpm / 60 * t
    pedal = BB + CRANK * np.column_stack([np.cos(theta), np.sin(theta)])
    ankle = pedal + np.array([0.0, -60.0])
    knee = np.array([_knee(HIP, a, forward) for a in ankle])
    shoulder = np.tile(HIP + np.array([forward * 520.0, -220.0]), (n, 1))
    elbow = np.tile(shoulder[0] + np.array([forward * 60.0, 300.0]), (n, 1))
    joints = dict(
        shoulder=shoulder, elbow=elbow, wrist=elbow + [forward * 250.0, 0],
        hip=np.tile(HIP, (n, 1)), knee=knee, ankle=ankle,
        heel=pedal + [-forward * 70.0, 0], foot_index=pedal + [forward * 70.0, 0],
    )
    far = {j: v + 5 for j, v in joints.items()}
    xy = {"left": joints, "right": far}
    vis = {"left": {j: np.full(n, 0.99) for j in joints}, "right": {j: np.full(n, 0.3) for j in joints}}
    return PoseTrack(fps, fps, 1080, 1920, np.arange(n), xy, vis), joints


def test_angle_at_right_angle():
    assert angle_at([1, 0], [0, 0], [0, 1]) == pytest.approx(90)


def test_fit_circle_recovers_centre():
    th = np.linspace(0, 2 * np.pi, 50)
    pts = np.column_stack([3 + 2 * np.cos(th), -1 + 2 * np.sin(th)])
    c, r = fit_circle(pts)
    assert c == pytest.approx([3, -1], abs=1e-6)
    assert r == pytest.approx(2, abs=1e-6)


def test_tilt_sign_follows_riding_direction():
    # elbow ahead of shoulder for a rider facing left
    assert tilt_from_vertical([100, 0], [90, 100], forward=-1) > 0
    assert tilt_from_vertical([100, 0], [90, 100], forward=1) < 0


def test_synthetic_rider_matches_ground_truth():
    track, j = synthetic_track()
    fit_rules = rules.load_rules()
    a = analysis.analyse(track, rules.measures(fit_rules))

    knee = angle_at(j["hip"], j["knee"], j["ankle"])
    assert a.side == "left"
    assert a.forward == -1
    assert len(a.revolutions) >= 4
    assert a.cadence_rpm == pytest.approx(90, rel=0.02)
    assert a.joints["bottom_bracket"][0] == pytest.approx(BB, abs=1.0)
    assert a.values["knee_extension_bdc"] == pytest.approx(knee.max(), abs=1.5)
    assert a.values["knee_flexion_tdc"] == pytest.approx(knee.min(), abs=1.5)
    hip = angle_at(j["shoulder"][0], HIP, BB)
    assert a.values["hip_angle_fitter"] == pytest.approx(hip, abs=0.5)
    assert a.values["upper_arm_from_vertical"] > 0


def test_scoring_statuses():
    fit_rules = rules.load_rules()
    s = {x.metric: x for x in rules.score(fit_rules, {
        "knee_extension_bdc": 144, "hip_angle_fitter": 90, "shoulder_angle": 98, "torso_angle": 20,
    })}
    assert s["knee_extension_bdc"].status == "in_target"
    assert s["hip_angle_fitter"].status == "too_low" and s["hip_angle_fitter"].advice
    assert s["shoulder_angle"].status == "acceptable"
    assert s["torso_angle"].status == "info"


def test_every_scored_rule_is_complete():
    for key, m in rules.load_rules()["metrics"].items():
        if m.get("scored", True):
            lo, hi = m["target"]
            alo, ahi = m["acceptable"]
            assert alo <= lo < hi <= ahi, key
            assert m["advice"]["too_low"] and m["advice"]["too_high"], key
        assert m["measure"] in analysis.AGGREGATORS, key


@pytest.mark.parametrize("mode", ["triathlon", "road"])
def test_both_modes_analyse_and_score(mode):
    track, _ = synthetic_track()
    fit_rules = rules.load_rules(mode=mode)
    a = analysis.analyse(track, rules.measures(fit_rules))
    scored = [s for s in rules.score(fit_rules, a.values) if s.status != "info"]
    assert len(scored) >= 5
    assert set(rules.measures(fit_rules)) <= set(a.series)


def test_road_rules_are_complete():
    for key, m in rules.load_rules(mode="road")["metrics"].items():
        if m.get("scored", True):
            lo, hi = m["target"]
            alo, ahi = m["acceptable"]
            assert alo <= lo < hi <= ahi, key
            assert m["advice"]["too_low"] and m["advice"]["too_high"], key


def synthetic_front(revs=6, fps=30.0, rpm=90.0, rock_deg=3.0, travel=(20.0, 10.0)):
    """Rider facing the camera. Rider's left appears on image right."""
    n = int(revs * 60 / rpm * fps)
    t = np.arange(n) / fps
    th = 2 * np.pi * rpm / 60 * t
    centre = np.array([540.0, 900.0])
    half = 100.0  # hip width 200 px
    tilt = np.radians(rock_deg / 2) * np.sin(th)
    off = np.column_stack([half * np.cos(tilt), half * np.sin(tilt)])
    lhip, rhip = centre + off, centre - off
    def leg(hip, sign, phase, amp):
        knee = hip + np.column_stack([sign * (10 + amp / 2 * (1 + np.sin(th + phase))), 300 + 80 * np.cos(th + phase)])
        ankle = hip + np.column_stack([np.full(n, sign * 5.0), 650 + 80 * np.cos(th + phase)])
        return knee, ankle
    lk, la = leg(lhip, +1, 0.0, travel[0])
    rk, ra = leg(rhip, -1, np.pi, travel[1])
    def side(hip, knee, ankle, sign):
        sh = hip + [sign * 40.0, -450.0]
        el = sh + [sign * -10.0, 250.0]
        return dict(shoulder=sh, elbow=el, wrist=el + [0, 50.0], hip=hip, knee=knee, ankle=ankle,
                    heel=ankle + [0, 20.0], foot_index=ankle + [0, 40.0])
    xy = {"left": side(lhip, lk, la, +1), "right": side(rhip, rk, ra, -1)}
    vis = {s: {j: np.full(n, 0.95) for j in xy[s]} for s in xy}
    return PoseTrack(fps, fps, 1080, 1920, np.arange(n), xy, vis)


def test_front_view_measures_rock_and_knee_travel():
    from perlustro import front
    fit_rules = rules.load_rules(mode="front")
    a = front.analyse_front(synthetic_front(), rules.measures(fit_rules))
    assert len(a.revolutions) >= 4
    assert a.cadence_rpm == pytest.approx(90, rel=0.05)
    assert a.values["hip_rock"] == pytest.approx(3.0, abs=0.5)
    assert a.values["knee_lateral_travel_left"] == pytest.approx(10.0, abs=1.0)   # 20 px / 200 px
    assert a.values["knee_lateral_travel_right"] == pytest.approx(5.0, abs=1.0)
    assert a.values["knee_travel_asymmetry"] == pytest.approx(50, abs=8)
    s = {x.metric: x for x in rules.score(fit_rules, a.values)}
    assert s["hip_rock"].status == "in_target"


def test_nan_is_reported_as_unavailable():
    s = rules.score(rules.load_rules(), {"knee_extension_bdc": float("nan")})
    assert s[0].status == "unavailable"


def test_quality_flags_wrong_view():
    from perlustro import quality
    track, _ = synthetic_track()
    checks = {c.name: c for c in quality.check(track, "front")}
    assert not checks["Camera head-on"].ok
    checks = {c.name: c for c in quality.check(synthetic_front(), "front", revolutions=6)}
    assert checks["Camera head-on"].ok and checks["Enough pedal strokes"].ok


def test_calibration_offset_shifts_knee_only():
    track, _ = synthetic_track()
    m = rules.measures(rules.load_rules())
    raw = analysis.analyse(track, m).values
    cal = analysis.analyse(track, m, offsets={"knee": -5.0}).values
    assert cal["knee_extension_bdc"] == pytest.approx(raw["knee_extension_bdc"] - 5, abs=1e-6)
    assert cal["hip_angle_fitter"] == pytest.approx(raw["hip_angle_fitter"], abs=1e-6)
    assert rules.load_offsets()["knee"] == -5.0
    assert rules.load_offsets(model="vitpose")["knee"] == -7.0


def test_aero_side_estimate_in_plausible_range():
    from perlustro import aero
    e = aero.from_side(15, 78, 75)
    assert 0.28 < e.frontal_area_m2 < 0.36
    assert 0.18 < e.cda_low < e.cda_high < 0.32
    assert aero.from_side(45, 74, 75).frontal_area_m2 > e.frontal_area_m2


def test_cfd_export_is_watertight(tmp_path):
    import trimesh
    from perlustro import cfd, openfoam
    track, _ = synthetic_track()
    a = analysis.analyse(track, rules.measures(rules.load_rules()))
    paths = cfd.export(a, 1.80, tmp_path / "geo", helmet="tt")
    for name in ("rider", "frame", "wheel_front", "wheel_rear"):
        assert trimesh.load(paths[name]).is_watertight, name
    case = openfoam.write_case(tmp_path / "geo", tmp_path / "case", mass_kg=85)
    for f in ("system/snappyHexMeshDict", "system/blockMeshDict", "0.orig/U", "Allrun", "results.py",
              "case_info.json", "constant/triSurface/rider.stl", "constant/triSurface/wheel_rear.stl"):
        assert (case / f).exists(), f
    u = (case / "0.orig/U").read_text()
    assert u.count("rotatingWallVelocity") == 2


def test_bike_geometry_moves_wheels():
    from perlustro import bike
    g = bike.BikeGeometry(wheelbase_mm=1000, chainstay_mm=410, bb_drop_mm=70)
    rear, front = g.axles()
    assert abs(front[0] - rear[0] - 1.0) < 1e-9
    assert abs(g.bb_height - (g.wheel_radius - 0.07)) < 1e-9


def test_cfd_results_summary(tmp_path):
    import json
    from perlustro import cfd_results
    (tmp_path / "case_info.json").write_text(json.dumps({"speed_ms": 11.11, "rho": 1.2, "omega": 33.7,
                                                         "mass_kg": 85, "total_frontal_area": 0.4,
                                                         "planes": {}}))
    for part, cd in (("total", 0.25), ("rider", 0.2), ("frame", 0.03)):
        d = tmp_path / "postProcessing" / part / "0"
        d.mkdir(parents=True)
        rows = "\n".join(f"{i} {cd} 0 0 0.01 0 0 0 0 0 0.002 0 0" for i in range(1, 201))
        (d / "coefficient.dat").write_text("# Time Cd Cd(f) Cd(r) Cl Cl(f) Cl(r) CmPitch CmRoll CmYaw Cs Cs(f) Cs(r)\n"
                                           + rows + "\n")
    out, _ = cfd_results.summarise(str(tmp_path))
    assert abs(out["cda"] - 0.25) < 1e-9 and abs(out["parts"]["rider"] - 0.2) < 1e-9
    assert 35 < out["speeds"][2]["kmh"] < 45      # 250 W at CdA 0.25
    row = out["power_table"][2]                   # 22 mph
    assert row["total_W"] > row["aero_W"] + row["rolling_W"]
    text = cfd_results.write_summary(out, tmp_path / "s.md", tmp_path / "s.json")
    assert "CdA 0.250" in text


def test_tape_measurements_change_body_size():
    from perlustro import cfd
    track, _ = synthetic_track()
    a = analysis.analyse(track, rules.measures(rules.load_rules()))
    avg = cfd.projected_area(cfd.rider_mesh(cfd.pose_from_video(a, 1.8)))
    big = cfd.projected_area(cfd.rider_mesh(cfd.pose_from_video(
        a, 1.8, body={"chest_width": 0.42, "thigh_circ": 0.65, "upper_arm_circ": 0.38})))
    assert big > avg * 1.05


def test_sweep_builds_cases_and_summarises(tmp_path):
    import json
    from perlustro import sweep
    track, _ = synthetic_track()
    a = analysis.analyse(track, rules.measures(rules.load_rules()))
    root = sweep.build(a, tmp_path / "sw", 1.8, ["position", "yaw"], mass_kg=85)
    names = [r["name"] for r in json.loads((root / "sweep.json").read_text())["runs"]]
    assert "pads_down_20mm" in names and "yaw_10" in names
    assert "rotatingWallVelocity" in (root / "yaw_10/openfoam_case/0.orig/U").read_text()
    # pads lower really lowers the elbows
    from perlustro import cfd
    p0 = cfd.pose_from_video(a, 1.8)
    p1 = sweep.pads_down(20)(p0)
    assert abs((p0.joints["near_elbow"][2] - p1.joints["near_elbow"][2]) - 0.02) < 0.004
    for n, cda in (("baseline", 0.25), ("pads_down_20mm", 0.24), ("yaw_10", 0.27)):
        d = root / n / "openfoam_case" / "results"
        d.mkdir(parents=True)
        (d / "summary.json").write_text(json.dumps({"cda": cda, "side_N": 5.0}))
    text = sweep.summarise(root)
    assert "Arm pads 20 mm lower" in text and "Crosswind" in text


def test_pdf_report(tmp_path):
    import json
    from perlustro import profile, report_pdf
    d = tmp_path / "run"
    d.mkdir()
    (d / "report.json").write_text(json.dumps({
        "video": "x.mov", "mode": "triathlon", "created": "today", "revolutions": 5, "cadence_rpm": 85,
        "headline": "Looks good", "recommendations": [{"area": "Saddle height", "why": "", "action": "Raise 5 mm"}],
        "metrics": [{"label": "Knee", "value": 140, "unit": "°", "target": [140, 148], "status": "in_target"}],
        "aero": {"cda_mid": 0.26}}))
    pdf = report_pdf.build(d, profile.Profile(weight_kg=75))
    assert pdf.exists() and pdf.read_bytes()[:4] == b"%PDF"


def test_road_reach_advice_respects_straight_elbows():
    from perlustro import coach
    from perlustro.rules import Score
    sh = Score("shoulder_angle", "Shoulder", 75, "too_low", (85, 95), (80, 100), "medium", "Try a stem 10 mm longer.")
    el = Score("elbow_angle", "Elbow", 165, "acceptable", (150, 165), (145, 172), "medium", "Bend the elbows.")
    reach = [r for r in coach.recommend([sh, el], mode="road") if r.area == "Reach"][0]
    assert "Don't lengthen the stem" in reach.action
    bent = Score("elbow_angle", "Elbow", 150, "in_target", (150, 165), (145, 172), "medium", None)
    reach = [r for r in coach.recommend([sh, bent], mode="road") if r.area == "Reach"][0]
    assert "stem 10 mm longer" in reach.action


def diagonal_track(angle_deg=45.0):
    """The synthetic side-view rider seen by a camera turned `angle_deg` from side-on."""
    from perlustro.pose import PoseTrack
    side_track, j = synthetic_track(revs=6)
    n = len(j["hip"])
    half_rev = int(round(30.0 * 60 / 90 / 2))
    lateral = dict(shoulder=190, elbow=100, wrist=80, hip=90, knee=100, ankle=85, heel=85, foot_index=85)
    s, c = np.sin(np.radians(90 - angle_deg)), np.cos(np.radians(90 - angle_deg))
    cx = BB[0]
    xy = {"left": {}, "right": {}}
    for name, v in j.items():
        far = np.roll(v, half_rev, axis=0) if name in ("knee", "ankle", "heel", "foot_index") else v
        for side, pts, sgn in (("left", v, 1), ("right", far, -1)):
            out = pts.astype(float).copy()
            out[:, 0] = cx + (pts[:, 0] - cx) * s + sgn * lateral[name] * c
            xy[side][name] = out
    vis = {"left": {k: np.full(n, 0.99) for k in j}, "right": {k: np.full(n, 0.6) for k in j}}
    return PoseTrack(30.0, 30.0, 1080, 1920, np.arange(n), xy, vis), j, lateral


def test_diagonal_view_recovers_side_angles_and_widths():
    from perlustro import diagonal
    track, j, lateral = diagonal_track(45)
    d = diagonal.measure(track)
    assert d.near == "left"
    assert d.angle_deg == pytest.approx(45, abs=2)
    assert d.halfwidth_px["shoulder"] == pytest.approx(190, rel=0.05)
    assert d.halfwidth_px["knee"] == pytest.approx(100, rel=0.08)
    side = diagonal.to_side_view(track, d)
    a = analysis.analyse(side, rules.measures(rules.load_rules()), side="left")
    knee = angle_at(j["hip"], j["knee"], j["ankle"])
    assert a.values["knee_extension_bdc"] == pytest.approx(np.max(knee), abs=2.5)
    sh = angle_at(j["hip"], j["shoulder"], j["elbow"])
    assert a.values["shoulder_angle"] == pytest.approx(np.median(sh), abs=2.5)


def test_diagonal_widths_reach_the_cfd_body():
    from perlustro import cfd
    track, _ = synthetic_track()
    a = analysis.analyse(track, rules.measures(rules.load_rules()))
    p = cfd.pose_from_video(a, 1.8, widths={"knee": 0.30, "elbow": 0.24, "shoulder": 0.36})
    assert abs(p.joints["near_knee"][1] - 0.15) < 1e-9 and abs(p.joints["far_elbow"][1] + 0.12) < 1e-9


def test_combined_pdf_report(tmp_path):
    import json
    from perlustro import profile, report_pdf
    dirs = []
    for view, metrics, recs, extra in (
        ("side", [{"label": "Knee", "value": 140, "unit": "°", "target": [140, 148], "status": "in_target"}],
         [{"area": "Reach", "why": "", "action": "Pads 1 cm forward"}], {}),
        ("front", [{"label": "Knee travel left vs right", "value": 40, "unit": "%", "target": [0, 30],
                    "status": "acceptable"}], [{"area": "Knee tracking", "why": "", "action": "Check cleats"}], {}),
        ("diagonal", [], [], {"widths_m": {"knee": 0.22, "hip": 0.22}}),
    ):
        d = tmp_path / view
        d.mkdir()
        (d / "report.json").write_text(json.dumps({
            "video": f"{view}.mov", "view": view, "mode": "triathlon", "created": "today", "view_ok": True,
            "headline": "", "recommendations": recs, "metrics": metrics, "aero": {"cda_mid": 0.26}, **extra}))
        dirs.append(d)
    pdf = report_pdf.build(dirs, profile.Profile(weight_kg=90))
    assert pdf.name == "perlustro_report_combined.pdf" and pdf.read_bytes()[:4] == b"%PDF"


def test_flow3d_streamlines_and_html(tmp_path):
    """Streamlines on a synthetic field go around a sphere, and both outputs get written."""
    import pytest
    pv = pytest.importorskip("pyvista")
    pytest.importorskip("plotly")
    import numpy as np
    from perlustro import flow3d
    g = pv.ImageData(dimensions=(60, 30, 30), spacing=(0.05,) * 3, origin=(-2.0, -0.75, 0.0))
    U = np.tile([-10.0, 0, 0], (g.n_points, 1))
    inside = np.linalg.norm(g.points - [0, 0, 0.7], axis=1) < 0.25
    U[inside] = 0
    g["U"] = U
    s = pv.Sphere(radius=0.25, center=(0, 0, 0.7))
    s["Cp"] = (s.points[:, 0] - 0) / 0.25
    surfaces = {"rider": s}
    sl = flow3d.streamlines(g, 10.0, surfaces, ny=3, nz=5)
    assert sl.n_points > 50
    pngs = flow3d.render_png(surfaces, sl, tmp_path / "3d")
    assert all(p.exists() and p.stat().st_size > 10000 for p in pngs)
    html = flow3d.render_html(surfaces, sl, tmp_path / "3d" / "flow3d.html")
    assert html.stat().st_size > 1_000_000


def test_scan_import_lines_up_and_cuts_trainer(tmp_path):
    """A fake phone scan (y-up, millimetres, turned, with floor and trainer) comes
    out upright, lined up with the model, without the trainer, and closed."""
    import json
    import pytest
    pytest.importorskip("pyvista")
    pytest.importorskip("scipy")
    import numpy as np
    import trimesh
    from perlustro import bike, cfd, scan
    track, _ = synthetic_track()
    a = analysis.analyse(track, rules.measures(rules.load_rules()))
    geo = tmp_path / "geo"
    cfd.export(a, 1.80, geo, helmet="tt")
    meta = json.loads((geo / "parts.json").read_text())
    parts = [trimesh.load(geo / f) for f in ("rider.stl", "frame.stl", "wheel_front.stl")]
    hx, _, hz = meta["hubs"]["wheel_rear"]
    trainer = trimesh.creation.box([0.2, 0.25, hz - 0.03])     # direct-drive unit under the rear hub
    trainer.apply_translation([hx, 0, (hz - 0.03) / 2])
    floor = trimesh.creation.box([3, 2, 0.01])
    floor.apply_translation([0, 0, -0.005])
    s = trimesh.util.concatenate(parts + [trainer, floor])
    s.apply_transform(trimesh.transformations.rotation_matrix(np.radians(30), [0, 0, 1]))
    s.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    s.apply_scale(1000)
    s.export(tmp_path / "scan.obj")
    info = scan.prepare(tmp_path / "scan.obj", geo, tmp_path / "out", scan.Nudge(pitch=0.008))
    assert info["floor_found"] and info["watertight"]
    assert info["fit_error_m"] < 0.015
    rider = trimesh.load(tmp_path / "out" / "rider.stl")
    frame = trimesh.load(tmp_path / "out" / "frame.stl")
    both = trimesh.util.concatenate([rider, frame])
    low = both.vertices[both.vertices[:, 2] < hz]
    # nothing of the trainer box under the rear hub
    in_trainer = (np.abs(low[:, 0] - hx) < 0.07) & (np.abs(low[:, 1]) < 0.1) & (low[:, 2] < hz - 0.1)
    assert in_trainer.sum() < 20
    assert (tmp_path / "out" / "scan_preview.png").exists()

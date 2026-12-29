"""Perlustro browser app. Start with:  streamlit run app.py  (or the Mac launcher)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from perlustro import profile as profile_mod
from perlustro.run import history, run

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
VIDEO_EXT = {".mov", ".mp4", ".m4v", ".avi"}
DEFAULT_FOLDERS = [ROOT / "Example_Bike_Fits", ROOT.parent / "Example_Bike_Fits", ROOT / "videos", Path.home() / "Movies"]

BADGE = {
    "in_target": ("On target", "green"),
    "acceptable": ("Near the edge", "orange"),
    "too_low": ("Too low", "red"),
    "too_high": ("Too high", "red"),
    "info": ("For info", "gray"),
    "unavailable": ("Couldn't measure", "gray"),
}

st.set_page_config(page_title="Perlustro bike fit", page_icon="🚴", layout="wide")
st.title("Perlustro")
st.caption("Triathlon and road bike fit from side- and front-view trainer videos")


def video_length(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return n / fps


SNAP_W = 380   # px: snapshots and before/after pictures (portrait phone videos are tall)


def flow3d_view(case: Path) -> None:
    """3D streamlines + surface pressure for a finished CFD case."""
    d = case / "results" / "3d"
    key = f"flow3d_{case}"
    if st.button("Make 3D flow pictures (about 30 s)", key=key):
        with st.spinner("Tracing streamlines around the rider..."):
            try:
                from perlustro import flow3d
                flow3d.make(case)
            except Exception as e:
                import traceback
                st.error(f"Could not make the 3D view: {e}")
                st.code(traceback.format_exc()[-2500:], language="text")
    pngs = sorted(d.glob("flow3d_*.png"))
    if pngs:
        st.caption("Lines show the air, coloured by its speed compared with yours (blue = slowed down, the wake). "
                   "The body is coloured by pressure: red pushes you back, blue is suction pulling from behind.")
        for i in range(0, len(pngs), 2):
            cols = st.columns(2)
            for c, p in zip(cols, pngs[i:i + 2]):
                c.image(str(p), use_container_width=True)
    if (d / "flow3d.html").exists():
        import streamlit.components.v1 as components
        with st.expander("Spin it in 3D (drag to rotate, scroll to zoom)"):
            components.html((d / "flow3d.html").read_text(), height=650)
        st.download_button("Download the 3D view (.html)", (d / "flow3d.html").read_bytes(),
                           file_name=f"flow3d_{case.parent.name}.html", mime="text/html", key=key + "_dl")


def combined_summary(results, mode_of: str) -> None:
    """One summary across several videos of the same position: fit angles from the
    side view, knee tracking from the front, widths from the diagonal."""
    from perlustro import coach as coach_mod
    st.subheader("Combined summary")
    ok = [x for x in results if not any(not c.ok and c.name.startswith("Camera") for c in x.checks)]
    rows = [{"Video": x.video.name if x.video else "?", "View": x.view.title(),
             "Camera check": "OK" if x in ok else "angled", "Used for": {
                 "side": "fit angles and coaching", "front": "knee tracking, hip rock",
                 "diagonal": "body widths for CFD"}[x.view]} for x in results]
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
    order = {area: i for i, (area, _, _) in enumerate(coach_mod.PRIORITY)}
    side0 = next((x for x in ok if x.view == "side"), None)
    # Front-view hip rock points at saddle height; trust the side view's knee angle over it.
    knee_ok = bool(side0) and any(s.metric == "knee_extension_bdc" and s.status in ("in_target", "acceptable")
                                  for s in side0.scores)
    recs = [(order.get(rec.area, 99), rec, x) for x in ok if x.view in ("side", "front")
            for rec in x.recommendations if rec.action and not (knee_ok and rec.area == "Hip stability")]
    recs.sort(key=lambda t: t[0])
    seen = set()
    shown = 0
    for _, rec, x in recs:
        if rec.area in seen:
            continue
        seen.add(rec.area)
        shown += 1
        with st.container(border=True):
            st.markdown(f"**{shown}. {rec.area}** ({x.view} view)")
            st.write(rec.action)
        if shown == 4:
            break
    if not shown:
        st.success("Every view is within range. Nice work.")
    side = next((x for x in ok if x.view == "side"), None)
    cols = st.columns(3)
    if side:
        v = {s.metric: s for s in side.scores}
        for c, k in zip(cols, ("knee_extension_bdc", "hip_angle_fitter" if mode_of == "triathlon" else "torso_angle",
                               "shoulder_angle")):
            if k in v and v[k].value == v[k].value:
                c.metric(v[k].label, f"{v[k].value:.0f}{v[k].unit}", help="From the side view")
    diag = next((x for x in results if x.widths_m), None)
    if diag:
        w = diag.widths_m
        st.caption("Widths from the diagonal view: " + ", ".join(
            f"{k.replace('_', ' ')} {v * 100:.0f} cm" for k, v in w.items()
            if k in ("shoulder", "elbow", "hip", "knee")) + ". These go into the CFD model.")
    if st.button("Make a one-page PDF report of all these views"):
        import time as _t
        from perlustro import report_pdf
        out = OUTPUT / f"{_t.strftime('%Y-%m-%d_%H%M%S')}_combined"
        out.mkdir(parents=True, exist_ok=True)
        sweeps = sorted((OUTPUT / "sweeps").glob("*/sweep_summary.json"), reverse=True)
        try:
            st.session_state.pdf_combined = str(report_pdf.build(
                [x.out_dir for x in results], prof, sweep_dir=sweeps[0].parent if sweeps else None,
                out_path=out / "perlustro_report_combined.pdf"))
        except Exception as e:
            import traceback
            st.error(f"Could not make the PDF: {e}")
            st.code(traceback.format_exc()[-2500:], language="text")
    pdfc = st.session_state.get("pdf_combined")
    if pdfc and Path(pdfc).exists():
        st.download_button("Download the combined PDF report", Path(pdfc).read_bytes(), file_name=Path(pdfc).name,
                           mime="application/pdf")
    st.divider()


PROFILE_PATH = OUTPUT / "profile.json"
prof = profile_mod.load(PROFILE_PATH)

# ---------------------------------------------------------------- choose video
with st.sidebar:
    with st.expander("Rider profile (for aero)", expanded=not prof.weight_kg):
        st.caption("Stays on this Mac. Needed for the aero estimate and CFD model.")
        h = st.number_input("Height (cm)", 140.0, 215.0, float(prof.height_cm or 180.0), 0.5)
        w = st.number_input("Weight (kg)", 40.0, 140.0, float(prof.weight_kg or 75.0), 0.5)
        pw = st.number_input("Arm-pad width, centre to centre (cm)", 0.0, 60.0, float(prof.pad_width_cm or 0.0), 0.5,
                             help="Used to scale front-view videos in the aero position. 0 = unknown.")
        hw = st.number_input("Hood width, centre to centre (cm)", 0.0, 60.0, float(prof.hood_width_cm or 0.0), 0.5,
                             help="Used to scale front-view road videos. 0 = unknown.")
        st.markdown("**Body measurements for the CFD model** (optional, cm)")
        st.caption("A tape measure and a mirror. Leave 0 to use averages for your height.")
        MEAS = [("shoulder_width_cm", "Shoulder width (outside to outside)"),
                ("chest_width_cm", "Chest width (under the armpits)"),
                ("chest_depth_cm", "Chest depth (front to back)"),
                ("hip_width_cm", "Hip width (widest point)"),
                ("thigh_circ_cm", "Thigh, around the thickest part"),
                ("calf_circ_cm", "Calf, around the thickest part"),
                ("upper_arm_circ_cm", "Upper arm, relaxed"),
                ("forearm_circ_cm", "Forearm, thickest part")]
        meas = {k: st.number_input(label, 0.0, 120.0, float(getattr(prof, k) or 0.0), 0.5, key=k) or None
                for k, label in MEAS}
        st.markdown("**Ride conditions** (for watts and speeds)")
        TYRES = {"Race tyres, smooth road (0.004)": 0.004, "Training tyres (0.005)": 0.005,
                 "Rough chip-seal (0.006)": 0.006}
        crr_label = st.selectbox("Tyres and road", list(TYRES),
                                 index=list(TYRES.values()).index(prof.crr) if prof.crr in TYRES.values() else 0)
        t1, t2 = st.columns(2)
        temp = t1.number_input("Air temperature (°C)", -10.0, 45.0, float(prof.air_temp_c), 1.0)
        elev = t2.number_input("Elevation (m)", 0.0, 3000.0, float(prof.elevation_m), 50.0)
        fcda = st.number_input("CdA from a field test (m², 0 = unknown)", 0.0, 0.6, float(prof.field_cda or 0.0),
                               0.001, format="%.3f",
                               help="Measured on the road with a power meter (see How to film, 'Measure your real "
                                    "CdA'). When set, watts and speeds use it instead of the estimate.")
        new = profile_mod.Profile(h, w, pw or None, hw or None, **meas, crr=TYRES[crr_label], air_temp_c=temp,
                                  elevation_m=elev, field_cda=fcda or None)
        if new != prof:
            profile_mod.save(new, PROFILE_PATH)
            prof = new

    st.header("1. Choose videos")
    default_folder = next((f for f in DEFAULT_FOLDERS if f.is_dir()), Path.home())
    folder = Path(st.text_input("Folder on this Mac", str(default_folder))).expanduser()
    files = sorted(p for p in folder.glob("*") if p.suffix.lower() in VIDEO_EXT) if folder.is_dir() else []
    chosen = st.multiselect("Videos: one, or several views of the same position", files, default=files[:1],
                            format_func=lambda p: p.name, placeholder="No videos in that folder")
    upload = st.file_uploader("…or drop a video here", type=[e[1:] for e in VIDEO_EXT])
    if upload is not None:
        tmp = Path(tempfile.gettempdir()) / f"perlustro_{upload.name}"
        if not tmp.exists() or tmp.stat().st_size != upload.size:
            tmp.write_bytes(upload.getbuffer())
        chosen = list(chosen) + [tmp]
    videos = [Path(p) for p in chosen]
    video = videos[0] if videos else None

    jobs = []
    if videos:
        mode_label = st.radio("Position in these videos", ["Triathlon (aero bars)", "Road (hands on hoods)"])
        mode = "road" if mode_label.startswith("Road") else "triathlon"
        from perlustro import pose_vitpose
        acc_ok = pose_vitpose.available()
        accurate = st.toggle("High accuracy (ViTPose+)", value=False, disabled=not acc_ok,
                             help="About 3x more precise joints, but several times slower. Diagonal views always "
                                  "use it when installed. "
                                  + ("First use downloads about 400 MB." if acc_ok else
                                     "Not installed: run  pip install -r requirements-accurate.txt  in .venv."))
        st.header("2. Camera view and steady part")
        for v in videos:
            with st.expander(v.name, expanded=len(videos) == 1):
                length = video_length(v)
                low = v.stem.lower()
                guess = 2 if "diag" in low else (1 if ("head" in low or "front" in low) else 0)
                vl = st.radio("Camera view", ["Side", "Front", "Diagonal"], index=guess, horizontal=True,
                              key=f"view_{v.name}",
                              help="Diagonal: camera about 45° round from the side, level with your hip. "
                                   "It measures your widths (knees, hips, shoulders, elbows) for the CFD model.")
                st_ = st.slider("Start (seconds)", 0.0, max(0.0, length - 3), min(3.0, max(0.0, length - 3)), 0.5,
                                key=f"start_{v.name}")
                du = st.slider("Seconds to analyse", 3.0, max(3.0, min(60.0, length - st_)),
                               min(15.0, max(3.0, length - st_)), 1.0, key=f"dur_{v.name}")
                sd = st.radio("Side facing the camera", ["Auto", "left", "right"], horizontal=True,
                              key=f"side_{v.name}") if vl == "Side" else "Auto"
                jobs.append(dict(video=v, view=vl.lower(), start=st_, duration=du, side=None if sd == "Auto" else sd,
                                 accurate=accurate or (vl == "Diagonal" and acc_ok)))
        go = st.button("Analyse my fit" + (f" ({len(videos)} videos)" if len(videos) > 1 else ""), type="primary",
                       use_container_width=True)
    else:
        go = False

tab_now, tab_history, tab_cda, tab_tips = st.tabs(["Analysis", "History", "Measure real CdA", "How to film"])

# ---------------------------------------------------------------- analysis
with tab_now:
    if videos and not go and "result" not in st.session_state:
        pv = st.columns(min(len(videos), 3) if len(videos) > 1 else [1, 2])
        for c, j in zip(pv, jobs[:3]):
            c.video(str(j["video"]), start_time=int(j["start"]))
            c.caption(f"{j['video'].name}: {j['view']} view")
        st.info("Pick the steady part of each video in the sidebar, then press **Analyse my fit**.")
    if not videos:
        st.info("Choose one or more videos in the sidebar to begin.")

    if go:
        st.session_state.pop("cfd_zip", None)
        st.session_state.pop("pdf", None)
        st.session_state.pop("pdf_combined", None)
        results = []
        for n, j in enumerate(jobs, 1):
            label = f"Video {n} of {len(jobs)} ({j['video'].name}): tracking joints…" if len(jobs) > 1 \
                else "Tracking your joints…"
            bar = st.progress(0.0, text=label)
            try:
                results.append(run(
                    j["video"], mode=mode, view=j["view"], start_s=j["start"], duration_s=j["duration"],
                    side=j["side"], out_root=OUTPUT, profile=prof, accurate=j["accurate"],
                    progress=lambda f, bar=bar, label=label: bar.progress(min(f, 1.0), text=label)))
            except Exception as e:  # show any problem in plain words
                st.error(f"Could not analyse {j['video'].name}: {e}")
            bar.empty()
        if not results:
            st.stop()
        st.session_state.results = results
        st.session_state.result = results[0]

    results = st.session_state.get("results") or ([st.session_state.result] if "result" in st.session_state else [])
    if len(results) > 1:
        combined_summary(results, mode_of=results[0].mode)
        names = [f"{x.video.name if x.video else '?'} ({x.view})" for x in results]
        k = st.radio("Details for", range(len(results)), format_func=lambda i: names[i], horizontal=True)
        st.session_state.result = results[k]
    session_widths = next((x.widths_m for x in results if x.widths_m), None)

    r = st.session_state.get("result")
    show = False
    if r:
        a = r.analysis
        bad = [c for c in r.checks if not c.ok]
        with st.expander(("⚠️ Recording check: " + f"{len(bad)} thing(s) to improve") if bad
                         else "✅ Recording check: all good", expanded=bool(bad)):
            for c in r.checks:
                st.markdown(f"{'✅' if c.ok else '⚠️'} **{c.name}.** {c.message}")
            if bad:
                st.caption("The numbers below may be off until these are fixed. See the How to film tab.")
        wrong_view = any(not c.ok and c.name.startswith("Camera") for c in r.checks)
        if wrong_view:
            st.error(f"This doesn't look like a {r.view} view, so the fit advice would be wrong. "
                     f"Check the Camera view setting in the sidebar, or re-film using the How to film tab.")
            show = st.checkbox("Show the numbers anyway")
        else:
            show = True

    if r and show:

        st.subheader("Coach's summary")
        if "within" in r.headline:
            st.success(r.headline)
        else:
            st.warning(r.headline)
        st.caption(f"{r.view.title()} view, judged as a **{r.mode}** position." if r.view == "side"
                   else "Front view: knee tracking, hip and shoulder rocking.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Pedal strokes analysed", len(a.revolutions))
        c2.metric("Cadence", f"{a.cadence_rpm:.0f} rpm" if a.cadence_rpm else "–")
        c3.metric("Camera", f"Side ({a.side})" if r.view == "side" else
                  (f"Diagonal, {r.camera_angle_deg:.0f}°" if r.view == "diagonal" else "Front"))
        if r.consistency:
            st.info(r.consistency)

        st.subheader("Scorecard")
        scored = [s for s in r.scores if s.target]
        cols = st.columns(max(1, len(scored)))
        for col, s in zip(cols, scored):
            text, color = BADGE[s.status]
            u = s.unit
            col.metric(s.label, f"{s.value:.0f}{u}", help=f"Target {s.target[0]:g}–{s.target[1]:g}{u}, "
                       f"OK {s.acceptable[0]:g}–{s.acceptable[1]:g}{u}. Confidence in this range: {s.confidence}.")
            col.markdown(f":{color}-badge[{text}]  \ntarget {s.target[0]:g}–{s.target[1]:g}{u}  \n"
                        f"OK {s.acceptable[0]:g}–{s.acceptable[1]:g}{u}")

        if r.view == "front" and r.mode == "triathlon":
            st.caption("Hip and shoulder rock aren't scored in the aero front view: your forearms, bars and head "
                       "hide those points from a head-on camera. Knee tracking is still reliable.")
        st.subheader("What to change, in order")
        if r.view == "diagonal":
            st.info("No fit advice from a diagonal view yet. Analyse a side video for that.")
        for n, rec in enumerate(r.recommendations if r.view != "diagonal" else [], 1):
            with st.container(border=True):
                st.markdown(f"**{n}. {rec.area}**")
                st.caption(rec.why)
                st.write(rec.action or "Looks good. Nothing to change here.")

        st.subheader("Aero estimate")
        if r.aero:
            e = r.aero
            a1, a2, a3 = st.columns(3)
            a1.metric("Frontal area", f"{e.frontal_area_m2:.3f} m²")
            a2.metric("Estimated CdA", f"{e.cda_low:.2f}–{e.cda_high:.2f} m²")
            from perlustro.cfd_results import power_parts, MPH
            rd = prof.ride()
            use = prof.field_cda or e.cda_mid
            pp = power_parts(40 / 3.6, use, (prof.weight_kg or 75) + 9, rd["rho"], rd["crr"], rd["drivetrain"])
            a3.metric(f"Pedal power for 40 km/h ({40 * MPH:.1f} mph)", f"≈{pp['total_W']:.0f} W",
                      help=f"Air {pp['aero_W']:.0f} W + rolling {pp['rolling_W']:.0f} W + drivetrain "
                           f"{pp['drivetrain_W']:.0f} W" + (" (using your field-tested CdA)" if prof.field_cda else ""))
            st.caption(f"From the {e.method}. Rough numbers for comparing positions filmed the same way; "
                       "typical CdA is 0.23–0.26 for an aggressive TT position and 0.27–0.30 for a moderate one.")
            for n in e.notes:
                st.info(n)
        elif r.view == "front":
            st.info("Add your arm-pad width (aero) or hood width (road) in **Rider profile** to measure "
                    "frontal area from this front view, then analyse again.")
        else:
            st.info("Add your weight in **Rider profile** to get an aero estimate, then analyse again.")

        if r.view == "diagonal" and r.widths_m:
            with st.expander("Widths measured from this diagonal view", expanded=True):
                names = {"shoulder": "Shoulders", "elbow": "Elbows", "wrist": "Wrists/hands", "hip": "Hip joints",
                         "knee": "Knees (average over the stroke)", "ankle": "Ankles", "foot_index": "Toes"}
                st.table(pd.DataFrame([{"Joint": names.get(k, k), "Centre to centre": f"{v * 100:.1f} cm "
                                        f"({v / 0.0254:.1f} in)"} for k, v in r.widths_m.items() if k in names]))
                st.caption(f"Camera measured at {r.camera_angle_deg:.0f}° from side-on. These widths replace "
                           "the averages in the CFD model. Angles above are corrected back to a true side view.")
        if r.view in ("side", "diagonal"):
            with st.expander("Export a 3D model for CFD (OpenFOAM)", expanded=bool(st.session_state.get("cfd_zip"))):
                st.caption("Builds a rough rider + bike shape posed from this video, plus a ready-to-run "
                           "OpenFOAM case. Use it to compare positions, not for absolute drag.")
                angles = st.multiselect("Crank angles", [0, 45, 90, 135], default=[0],
                                        help="0 = cranks level with this side's foot forward. Several angles "
                                             "give a drag-through-the-pedal-stroke profile.")
                cores = st.slider("CPU cores for OpenFOAM", 1, 12, 4)
                from perlustro import bike as bike_mod
                BIKE_PATH = OUTPUT / "bike.json"
                g0 = bike_mod.load(BIKE_PATH)
                helmet = st.radio("Helmet", ["TT (long tail)", "Road", "None"], horizontal=True,
                                  index=0 if r.mode == "triathlon" else 1)
                with st.popover("Bike geometry (from the maker's chart)"):
                    st.caption("Defaults are a typical tri bike. Saddle and bars come from your video; "
                               "these set the frame and wheels.")
                    c1, c2 = st.columns(2)
                    gnew = bike_mod.BikeGeometry(
                        stack_mm=c1.number_input("Stack (mm)", 400.0, 700.0, float(g0.stack_mm), 1.0),
                        reach_mm=c2.number_input("Reach (mm)", 300.0, 500.0, float(g0.reach_mm), 1.0),
                        head_tube_mm=c1.number_input("Head tube (mm)", 60.0, 250.0, float(g0.head_tube_mm), 1.0),
                        head_angle_deg=c2.number_input("Head angle (°)", 68.0, 76.0, float(g0.head_angle_deg), 0.1),
                        wheelbase_mm=c1.number_input("Wheelbase (mm)", 900.0, 1150.0, float(g0.wheelbase_mm), 1.0),
                        chainstay_mm=c2.number_input("Chainstay (mm)", 380.0, 460.0, float(g0.chainstay_mm), 1.0),
                        bb_drop_mm=c1.number_input("BB drop (mm)", 50.0, 90.0, float(g0.bb_drop_mm), 1.0),
                        tyre_width_mm=c2.number_input("Tyre width (mm)", 20.0, 40.0, float(g0.tyre_width_mm), 1.0),
                        front_rim_depth_mm=c1.number_input("Front rim depth (mm)", 15.0, 100.0,
                                                           float(g0.front_rim_depth_mm), 1.0),
                        rear_rim_depth_mm=c2.number_input("Rear rim depth (mm)", 15.0, 100.0,
                                                          float(g0.rear_rim_depth_mm), 1.0),
                        rear_disc=c1.checkbox("Rear disc wheel", g0.rear_disc),
                        aero_frame=c2.checkbox("Aero tube shapes", g0.aero_frame),
                        bike_weight_kg=c1.number_input("Bike weight (kg)", 5.0, 15.0, float(g0.bike_weight_kg), 0.1),
                    )
                    if gnew != g0:
                        bike_mod.save(gnew, BIKE_PATH)
                # Widths (knees, hips, shoulders, elbows): from this diagonal run, or a saved one
                widths = r.widths_m or session_widths
                if widths and not r.widths_m:
                    st.caption("Using the body widths measured from the diagonal video in this analysis.")
                if not widths:
                    diag_runs = [h for h in history(OUTPUT) if h.get("widths_m")]
                    if diag_runs:
                        pick_w = st.selectbox("Body widths from a diagonal video",
                                              ["Averages for my height"] + [f"{h['created']}  {Path(h['video']).name}"
                                                                            for h in diag_runs])
                        if pick_w != "Averages for my height":
                            widths = diag_runs[[f"{h['created']}  {Path(h['video']).name}" for h in diag_runs]
                                               .index(pick_w)]["widths_m"]
                    else:
                        st.caption("Tip: analyse a diagonal video once to use your real knee, hip, shoulder and "
                                   "elbow widths here.")
                use_outline = st.checkbox("Measure body thickness from the video outline", value=r.view == "side",
                                          disabled=r.view != "side",
                                          help="Tape measurements in Rider profile take priority over this.")
                # A 3D scan of the rider (phone app) in place of the modelled body
                SCANS = OUTPUT / "scans"
                SCANS.mkdir(parents=True, exist_ok=True)
                up = st.file_uploader("3D scan of you on the bike (optional: OBJ, PLY, GLB or STL)",
                                      type=["obj", "ply", "glb", "stl"],
                                      help="Scaniverse or Polycam on the iPhone: someone walks around you holding "
                                           "your position with the cranks level. Export as OBJ or PLY.")
                if up is not None and not (SCANS / up.name).exists():
                    (SCANS / up.name).write_bytes(up.getvalue())
                scan_files = sorted(p for p in SCANS.iterdir() if p.suffix.lower() in (".obj", ".ply", ".glb", ".stl"))
                scan_pick = st.selectbox("Body shape", ["Model from the video"] + [p.name for p in scan_files])
                nudge = None
                if scan_pick != "Model from the video":
                    from perlustro import scan as scan_mod
                    st.caption("The scan replaces the modelled rider and bike; the spinning model wheels stay. "
                               "It is lined up automatically. Check the preview after building and nudge if needed. "
                               "Scans are taken with the cranks level, so only the 0° case uses it.")
                    with st.popover("Nudge the scan"):
                        c1, c2 = st.columns(2)
                        nudge = scan_mod.Nudge(
                            dx=c1.number_input("Forward (cm)", -30.0, 30.0, 0.0, 0.5) / 100,
                            dz=c2.number_input("Up (cm)", -20.0, 20.0, 0.0, 0.5) / 100,
                            dy=c1.number_input("Left (cm)", -10.0, 10.0, 0.0, 0.5) / 100,
                            yaw_deg=c2.number_input("Turn (°)", -10.0, 10.0, 0.0, 0.5),
                            flip=c1.checkbox("Rider faces the wrong way"),
                            low_keep=c2.number_input("Trainer cut, keep within (cm) of bike", 2.0, 15.0, 4.5,
                                                     0.5) / 100)
                if st.button("Build CFD model", disabled=not angles):
                    from perlustro import cfd, openfoam
                    import shutil
                    with st.spinner("Building geometry and OpenFOAM cases…"):
                        root = r.out_dir / "cfd"
                        body = {}
                        if use_outline:
                            import numpy as np
                            from perlustro import silhouette
                            J = a.joints
                            px = (np.nanmedian(np.linalg.norm(J["hip"] - J["knee"], axis=1))
                                  + np.nanmedian(np.linalg.norm(J["knee"] - J["ankle"], axis=1)))
                            scale = (cfd.THIGH + cfd.SHANK) * prof.height_cm / 100 / px
                            n = len(r.frame_indices)
                            got = silhouette.measure(r.video, r.frame_indices, J,
                                                     list(range(0, n, max(1, n // 40))), scale)
                            body, rejected = silhouette.body_from_outline(got, prof.height_cm / 100)
                            st.session_state.outline = (body, rejected)
                        body.update(prof.body())   # tape measurements win
                        for ang in angles:
                            d = root / f"crank_{ang:03d}"
                            if r.mode == "triathlon":
                                half = (prof.pad_width_cm or 20) / 200
                            else:
                                half = (prof.hood_width_cm or 40) / 200
                            use_scan = nudge is not None and ang == 0
                            geo = d / ("geometry_model" if use_scan else "geometry")
                            cfd.export(a, prof.height_cm / 100, geo, ang, half, body, bike=gnew,
                                       widths=widths,
                                       helmet={"TT (long tail)": "tt", "Road": "road"}.get(helmet, "none"),
                                       aero_bars=r.mode == "triathlon")
                            if use_scan:
                                st.session_state.scan_info = scan_mod.prepare(SCANS / scan_pick, geo,
                                                                              d / "geometry", nudge)
                            mass = (prof.weight_kg + gnew.bike_weight_kg) if prof.weight_kg else None
                            openfoam.write_case(d / "geometry", d / "openfoam_case", cores=cores, mass_kg=mass,
                                                ride=prof.ride())
                        zip_path = shutil.make_archive(str(r.out_dir / "perlustro_cfd"), "zip", root)
                    st.session_state.cfd_zip = zip_path
                if st.session_state.get("cfd_zip"):
                    z = Path(st.session_state.cfd_zip)
                    st.success(f"Saved to {z.parent / 'cfd'}")
                    if st.session_state.get("outline"):
                        got, rej = st.session_state.outline
                        if got:
                            st.caption("From the video outline: " + ", ".join(
                                f"{k.replace('_', ' ')} {v * 100:.0f} cm" for k, v in got.items())
                                + (". Not used (overlapping body parts): " + ", ".join(k.replace('_', ' ') for k in rej)
                                   if rej else ""))
                    si = st.session_state.get("scan_info")
                    if si and Path(si["dir"]).exists():
                        st.markdown(f"**Scan used: {si['file']}**. Lined up with the video model to "
                                    f"{si['fit_error_m'] * 1000:.0f} mm. Frontal area {si['frontal_area']:.3f} m² "
                                    f"(video model {si['model_frontal_area']:.3f} m²).")
                        if si["fit_error_m"] > 0.03:
                            st.warning("The scan doesn't line up well with the video model. Check the preview "
                                       "and nudge it, or tick 'Rider faces the wrong way'.")
                        st.image(str(Path(si["dir"]) / "scan_preview.png"), use_container_width=True)
                    st.download_button("Download CFD files (.zip)", z.read_bytes(), file_name=z.name)
                    st.code(f'cd "{z.parent / "cfd" / "crank_000" / "openfoam_case"}"\n./run_docker.sh',
                            language="bash")
                # Results of any case that has been run (run_docker.sh writes results/)
                for summ in sorted((r.out_dir / "cfd").glob("crank_*/openfoam_case/results/summary.md")):
                    res = summ.parent
                    st.markdown(f"**CFD results, {res.parent.parent.name.replace('_', ' ')}°**")
                    st.markdown(summ.read_text().split("\n", 2)[2])
                    pics = [p for p in ("side_mid", "side_leg", "top_hip", "top_knee", "wake_near", "wake_far",
                                        "surface_pressure", "convergence") if (res / f"{p}.png").exists()]
                    for i in range(0, len(pics), 2):
                        cols = st.columns(2)
                        for c, pname in zip(cols, pics[i:i + 2]):
                            c.image(str(res / f"{pname}.png"), use_container_width=True)
                    flow3d_view(res.parent)

        sweeps = sorted((OUTPUT / "sweeps").glob("*/sweep_summary.md"), reverse=True)
        if sweeps:
            with st.expander("CFD sweep results (position changes, pedal stroke, mesh, crosswind)"):
                pick = st.selectbox("Sweep", sweeps, format_func=lambda p: p.parent.name)
                st.markdown(pick.read_text().split("\n", 2)[2])
                if (pick.parent / "sweep_chart.png").exists():
                    st.image(str(pick.parent / "sweep_chart.png"), use_container_width=True)
                cases = sorted(c.parent for c in pick.parent.glob("**/case_info.json")
                               if any(c.parent.glob("[1-9]*/U")))
                if cases:
                    case = st.selectbox("3D flow for case", cases,
                                        format_func=lambda c: str(c.relative_to(pick.parent)))
                    flow3d_view(case)
        else:
            pick = None
        if st.button("Make a one-page PDF report"):
            from perlustro import report_pdf
            try:
                st.session_state.pdf = str(report_pdf.build(r.out_dir, prof, sweep_dir=pick.parent if pick else None))
            except Exception as e:
                import traceback
                st.error(f"Could not make the PDF: {e}")
                st.code(traceback.format_exc()[-2500:], language="text")
                st.caption("Copy this box into the chat so it can be fixed.")
        if st.session_state.get("pdf") and Path(st.session_state.pdf).exists():
            pdf = Path(st.session_state.pdf)
            st.download_button("Download the PDF report", pdf.read_bytes(), file_name=pdf.name, mime="application/pdf")

        st.subheader("Your position")
        i1, i2 = st.columns(2)
        i1.image(str(r.snapshots["bottom_of_stroke"]), caption="Bottom of the stroke", width=SNAP_W)
        i2.image(str(r.snapshots["top_of_stroke"]), caption="Top of the stroke", width=SNAP_W)

        st.subheader("Angles through the pedal stroke")
        if r.view == "front":
            cols_ = {"Left knee from midline (% hip width)": "knee_lateral_travel_left",
                     "Right knee from midline (% hip width)": "knee_lateral_travel_right",
                     "Hip tilt (°)": "hip_rock"}
        else:
            cols_ = {"Knee": "knee_extension_bdc", "Hip (fitter)": "hip_angle_fitter",
                     "Shoulder": "shoulder_angle", "Elbow": "elbow_angle"}
        df = pd.DataFrame({"seconds": r.times_s, **{k: a.series[v] for k, v in cols_.items()}}).set_index("seconds")
        st.line_chart(df, height=280)

        with st.expander("Extra measurements (not scored)"):
            for s in r.scores:
                if not s.target:
                    st.write(f"**{s.label}:** " + ("couldn't measure" if s.value != s.value
                                                   else f"{s.value:.1f}{s.unit}"))
        st.caption(f"Saved to {r.out_dir}")

# ---------------------------------------------------------------- history
def _label(d):
    view = d.get("view", "side")
    kind = "front" if view == "front" else d.get("mode", "triathlon")
    return f"{d.get('created', '')} · {Path(d['video']).name} · {kind}"


with tab_history:
    past = history(OUTPUT)
    if not past:
        st.info("Your past analyses will appear here so you can compare before and after a change.")
    else:
        st.subheader("Before and after")
        st.caption("Pick the analysis from before a change and the one after it.")
        b1, b2 = st.columns(2)
        after = b2.selectbox("After", past, index=0, format_func=_label)
        kind = (after.get("view", "side"), after.get("mode"))
        same = [k for k, d in enumerate(past) if d is not after and (d.get("view", "side"), d.get("mode")) == kind]
        before = b1.selectbox("Before", past, index=same[0] if same else min(1, len(past) - 1),
                              format_func=_label)
        if before is after:
            st.info("Pick two different analyses to compare.")
        else:
            if (before.get("view", "side"), before.get("mode")) != (after.get("view", "side"), after.get("mode")):
                st.warning("These two use different camera views or positions, so only shared measurements are compared.")
            bm = {m["metric"]: m for m in before["metrics"]}
            rows = []
            for m in after["metrics"]:
                if m["metric"] not in bm:
                    continue
                b, a_ = bm[m["metric"]]["value"], m["value"]
                rows.append({
                    "Measurement": m["label"],
                    "Before": round(b, 1), "After": round(a_, 1), "Change": round(a_ - b, 1),
                    "Target": f"{m['target'][0]:g}–{m['target'][1]:g}" if m.get("target") else "",
                    "Before status": BADGE[bm[m["metric"]]["status"]][0],
                    "After status": BADGE[m["status"]][0],
                })
            if before.get("aero") and after.get("aero"):
                b, a_ = before["aero"]["cda_mid"], after["aero"]["cda_mid"]
                rows.append({"Measurement": "Estimated CdA (m²)", "Before": round(b, 3), "After": round(a_, 3),
                             "Change": round(a_ - b, 3), "Target": "lower is faster",
                             "Before status": "", "After status": ""})
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            better = sum(1 for m in after["metrics"] if m["metric"] in bm and m["status"] == "in_target"
                         and bm[m["metric"]]["status"] != "in_target")
            worse = sum(1 for m in after["metrics"] if m["metric"] in bm and bm[m["metric"]]["status"] == "in_target"
                        and m["status"] != "in_target")
            st.markdown(f"**{better}** measurement(s) moved onto target, **{worse}** moved off target.")
            for name, cap in (("bottom_of_stroke", "Bottom of the stroke"), ("top_of_stroke", "Top of the stroke")):
                p1, p2 = Path(before["folder"]) / f"{name}.jpg", Path(after["folder"]) / f"{name}.jpg"
                if p1.exists() and p2.exists():
                    i1, i2 = st.columns(2)
                    i1.image(str(p1), caption=f"Before: {cap.lower()}", width=SNAP_W)
                    i2.image(str(p2), caption=f"After: {cap.lower()}", width=SNAP_W)

        st.subheader("All analyses")
        rows = []
        for d in past:
            row = {"When": d.get("created", ""), "View": d.get("view", "side").title(),
                   "Mode": d.get("mode", "triathlon").title(), "Video": Path(d["video"]).name}
            for m in d["metrics"]:
                if m.get("target") and m["value"] == m["value"]:
                    row[m["label"]] = round(m["value"])
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Change one thing at a time, re-film, and compare.")

# ---------------------------------------------------------------- tips
# ---------------------------------------------------------------- calibrate from a ride
with tab_cda:
    from perlustro import calibrate, cfd_results as cr
    from perlustro import bike as bike_mod
    st.subheader("Measure your real CdA from a ride")
    st.caption("Uses a ride recorded with a power meter. Perlustro rebuilds the road's hills from your power and "
               "speed (the virtual elevation method). The CdA that makes those hills match the real ones is your "
               "real drag area. Once saved, watts and speeds everywhere in the app use it.")
    with st.expander("How to ride the test", expanded=False):
        st.markdown("""
- You need a **power meter** (pedals, crank or hub) paired to your bike computer. Heart rate and GPS alone can't give a CdA.
- Use a **quiet road loop or out-and-back** of 1–3 km with no stop signs. Gentle hills are fine.
- Pick a **calm day** (wind under about 10 km/h / 6 mph). Wind is the biggest source of error.
- Ride **3–5 laps holding your aero position**, without braking. Vary your effort a little between laps.
- A **speed sensor** on the wheel is better than GPS speed. A **barometric altimeter** (most bike computers have one) helps.
- Record at 1-second intervals. Export the **.fit** file from your bike computer, Garmin Connect, Wahoo or Strava ("Export original").
- To compare positions, ride the same loop in each position on the same day.
""")
    c1, c2 = st.columns([2, 1])
    ride_file = c1.file_uploader("Ride file (.fit or .csv)", type=["fit", "csv"],
                                 help="CSV columns: time (s), power (W), speed (m/s), optional altitude (m).")
    demo = c2.toggle("Use a demo ride", value=False, help="A made-up hilly loop with a known CdA of 0.270 m².")
    bike_w = bike_mod.load(OUTPUT / "bike.json").bike_weight_kg
    default_mass = float((prof.weight_kg or 75.0) + bike_w + 1.0)
    ride = None
    try:
        if ride_file is not None:
            tmp = Path(tempfile.gettempdir()) / f"perlustro_ride_{ride_file.name}"
            tmp.write_bytes(ride_file.getbuffer())
            ride = calibrate.read_ride(tmp)
        elif demo:
            ride = calibrate.synthetic_ride(cda=0.27, crr=prof.crr, mass=default_mass,
                                             rho=cr.air_density(prof.air_temp_c, 0.0))
    except Exception as e:  # noqa: BLE001
        st.error(f"Couldn't read that file: {e}")
    if ride is not None:
        m1, m2, m3 = st.columns(3)
        mass = m1.number_input("Rider + bike + kit (kg)", 40.0, 200.0, default_mass, 0.5,
                               help=f"Your weight from Rider profile + bike ({bike_w:.1f} kg) + 1 kg for "
                                    "shoes, helmet and bottles.")
        m1.caption(f"= {mass * 2.20462:.0f} lb")
        temp = m2.number_input("Air temperature on the ride (°C)", -10.0, 45.0, float(prof.air_temp_c), 1.0)
        m2.caption(f"= {temp * 9 / 5 + 32:.0f} °F")
        elev0 = float(np.nanmean(ride.altitude)) if ride.altitude is not None else float(prof.elevation_m)
        elev = m3.number_input("Elevation of the road (m)", -100.0, 4000.0, round(max(elev0, 0.0), 0), 10.0)
        rho = cr.air_density(temp, elev)
        m3.caption(f"Air density {rho:.3f} kg/m³")
        o1, o2 = st.columns(2)
        crr_mode = o1.radio("Rolling resistance", [f"Use my tyres' Crr ({prof.crr})", "Solve for Crr too"],
                            help="Solving for both needs a varied speed. Fixing Crr is steadier.")
        has_alt = ride.altitude is not None
        meth = o2.radio("Match against", (["Recorded elevation", "Loop returns to start"] if has_alt
                                          else ["Loop returns to start"]),
                        help="Loop: the section must start and finish at the same spot (whole laps).")
        tmin, tmax = float(ride.t[0]) / 60, float(ride.t[-1]) / 60
        rng = st.slider("Section to use (minutes into the ride): just the laps in your aero position",
                        tmin, tmax, (tmin, tmax), 0.25)
        try:
            f = calibrate.fit(ride, mass, rho=rho, crr=None if crr_mode.startswith("Solve") else prof.crr,
                              t_from=rng[0] * 60, t_to=rng[1] * 60,
                              method="altitude" if meth.startswith("Recorded") else "loop")
        except ValueError as e:
            st.warning(str(e))
            f = None
        if f is not None:
            r1, r2, r3, r4, r5 = st.columns(5)
            r1.metric("Your CdA (m²)", f"{f.cda:.3f}")
            r2.metric("Crr (solved)" if f.crr_fitted else "Crr (fixed)", f"{f.crr:.4f}")
            r3.metric("Avg speed (km/h)", f"{f.mean_speed * 3.6:.1f}")
            r4.metric("Avg speed (mph)", f"{f.mean_speed * 2.23694:.1f}")
            r5.metric("Avg power (W)", f"{f.mean_power:.0f}")
            if f.method == "altitude":
                st.caption(f"Virtual and real elevation differ by {f.rmse_m:.2f} m on average (RMS). Under about "
                           "1 m on a few-km loop is a good test.")
            for w_ in f.warnings:
                st.warning(w_)
            df = pd.DataFrame({"minutes": f.t / 60, "Virtual elevation (m)": f.virtual_elev})
            if f.real_elev is not None:
                df["Recorded elevation (m)"] = f.real_elev
            st.line_chart(df.set_index("minutes"), height=260,
                          color=["#e4572e", "#1f77b4"][:len(df.columns) - 1])
            st.caption("If the CdA is right, the two lines lie on top of each other. On a loop, each lap ends at "
                       "the same height. If the virtual line drifts up lap after lap, the real CdA is higher; "
                       "if it drifts down, lower.")
            rows = []
            for P in (150, 200, 250, 300):
                v = cr.speed_for(P, f.cda, mass, rho, f.crr)
                rows.append({"Power": f"{P} W", "km/h": round(v * 3.6, 1), "mph": round(v * 2.23694, 1),
                             "40 km (24.9 mi)": cr.hms(40000 / v), "180 km (112 mi)": cr.hms(180000 / v)})
            st.markdown("**Flat-road speed with this CdA**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
            save_crr = f.crr_fitted and st.checkbox(f"Also save Crr {f.crr:.4f} for my tyres", value=False)
            if st.button("Use this CdA", type="primary", disabled=demo and ride_file is None):
                import dataclasses
                upd = dataclasses.replace(prof, field_cda=round(f.cda, 4),
                                          **({"crr": round(f.crr, 4)} if save_crr else {}))
                profile_mod.save(upd, PROFILE_PATH)
                st.success(f"Saved. Watts and speeds now use your measured CdA of {f.cda:.3f} m². "
                           "It's shown in Rider profile as 'CdA from a field test'.")

with tab_tips:
    st.subheader("Recording guide")
    st.markdown("""
Perlustro checks every video for these and tells you what to fix.

**Both views**
- Phone on a **tripod** (not hand-held), lens at **hip height**, 2–3 m away.
- **Whole rider and bike** in frame, with a little space around you.
- **Even light** from in front of you or overhead; don't film toward a window.
- **Fitted clothing**; shorts and a tight top or bare legs work best.
- Warm up, then ride **steady at race effort** for 30 seconds or more.
- Bike level on the trainer.
""")
    c1, c2 = st.columns(2)
    c1.markdown("""
**Side view** (for angles)
- Camera exactly **side-on**, square to the bike, level with the bottom bracket or hip.
- Film the side facing the camera; do both sides if you can.
- Choose *Side* and your position (*Triathlon* or *Road*) in the sidebar.
""")
    c2.markdown("""
**Front view** (for knee tracking and rocking)
- Camera straight **in front of the bike**, lined up with the top tube, at knee-to-hip height.
- Both knees, feet and hips must be clearly visible; move the bars' bottle or computer if they block.
- Choose *Front* in the sidebar.

**Diagonal view** (corrected angles plus your widths for the CFD model)
- Camera about **45° round from the side**, towards the front of the bike, level with your hip,
  3 m or more away so near and far sides look the same size. Keep the phone level, not tilted down.
- Both knees, both elbows and both shoulders should be visible. The pedal circle must be in view.
- Choose *Diagonal* in the sidebar. The app works out the camera angle itself from how your legs look through the stroke.
""")

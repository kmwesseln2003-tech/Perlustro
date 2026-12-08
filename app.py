"""Perlustro browser app. Start with:  streamlit run app.py  (or the Mac launcher)."""

from __future__ import annotations

import tempfile
from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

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
}

st.set_page_config(page_title="Perlustro bike fit", page_icon="🚴", layout="wide")
st.title("Perlustro")
st.caption("Triathlon and road bike fit from a side-view trainer video")


def video_length(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return n / fps


# ---------------------------------------------------------------- choose video
with st.sidebar:
    st.header("1. Choose a video")
    default_folder = next((f for f in DEFAULT_FOLDERS if f.is_dir()), Path.home())
    folder = Path(st.text_input("Folder on this Mac", str(default_folder))).expanduser()
    files = sorted(p for p in folder.glob("*") if p.suffix.lower() in VIDEO_EXT) if folder.is_dir() else []
    picked = st.selectbox("Video", files, format_func=lambda p: p.name, index=0 if files else None,
                          placeholder="No videos in that folder")
    upload = st.file_uploader("…or drop a video here", type=[e[1:] for e in VIDEO_EXT])
    if upload is not None:
        tmp = Path(tempfile.gettempdir()) / f"perlustro_{upload.name}"
        if not tmp.exists() or tmp.stat().st_size != upload.size:
            tmp.write_bytes(upload.getbuffer())
        picked = tmp

    video = Path(picked) if picked else None
    if video:
        length = video_length(video)
        st.header("2. Pick the steady part")
        start = st.slider("Start (seconds)", 0.0, max(0.0, length - 3), min(5.0, max(0.0, length - 3)), 0.5)
        duration = st.slider("Seconds to analyse", 3.0, max(3.0, min(60.0, length - start)),
                             min(15.0, max(3.0, length - start)), 1.0)
        mode_label = st.radio("Position in this video", ["Triathlon (aero bars)", "Road (hands on hoods)"])
        mode = "road" if mode_label.startswith("Road") else "triathlon"
        side = st.radio("Side facing the camera", ["Auto", "left", "right"], horizontal=True)
        go = st.button("Analyse my fit", type="primary", use_container_width=True)
    else:
        go = False

tab_now, tab_history, tab_tips = st.tabs(["Analysis", "History", "How to film"])

# ---------------------------------------------------------------- analysis
with tab_now:
    if video and not go and "result" not in st.session_state:
        st.video(str(video), start_time=int(start))
        st.info("Pick the part of the video where you are steady in the aero position, then press **Analyse my fit**.")
    if not video:
        st.info("Choose a video in the sidebar to begin.")

    if go:
        bar = st.progress(0.0, text="Tracking your joints…")
        try:
            st.session_state.result = run(
                video, mode=mode, start_s=start, duration_s=duration, side=None if side == "Auto" else side,
                out_root=OUTPUT, progress=lambda f: bar.progress(min(f, 1.0), text="Tracking your joints…"),
            )
        except Exception as e:  # show any problem in plain words
            bar.empty()
            st.error(f"Could not analyse this video: {e}")
            st.stop()
        bar.empty()

    r = st.session_state.get("result")
    if r:
        a = r.analysis
        st.subheader("Coach's summary")
        if "within" in r.headline:
            st.success(r.headline)
        else:
            st.warning(r.headline)
        st.caption(f"Judged as a **{r.mode}** position.")
        c1, c2, c3 = st.columns(3)
        c1.metric("Pedal strokes analysed", len(a.revolutions))
        c2.metric("Cadence", f"{a.cadence_rpm:.0f} rpm" if a.cadence_rpm else "–")
        c3.metric("Side facing camera", a.side.title())
        if r.consistency:
            st.info(r.consistency)

        st.subheader("Scorecard")
        scored = [s for s in r.scores if s.status != "info"]
        cols = st.columns(len(scored))
        for col, s in zip(cols, scored):
            text, color = BADGE[s.status]
            col.metric(s.label, f"{s.value:.0f}°", help=f"Target {s.target[0]:g}–{s.target[1]:g}°, "
                       f"OK {s.acceptable[0]:g}–{s.acceptable[1]:g}°. Confidence in this range: {s.confidence}.")
            col.markdown(f":{color}-badge[{text}]  \ntarget {s.target[0]:g}–{s.target[1]:g}°  \n"
                        f"OK {s.acceptable[0]:g}–{s.acceptable[1]:g}°")

        st.subheader("What to change, in order")
        for n, rec in enumerate(r.recommendations, 1):
            with st.container(border=True):
                st.markdown(f"**{n}. {rec.area}**")
                st.caption(rec.why)
                st.write(rec.action or "Looks good. Nothing to change here.")

        st.subheader("Your position")
        i1, i2 = st.columns(2)
        i1.image(str(r.snapshots["bottom_of_stroke"]), caption="Bottom of the stroke", use_container_width=True)
        i2.image(str(r.snapshots["top_of_stroke"]), caption="Top of the stroke", use_container_width=True)

        st.subheader("Angles through the pedal stroke")
        df = pd.DataFrame({
            "seconds": r.times_s,
            "Knee": a.series["knee_extension_bdc"],
            "Hip (fitter)": a.series["hip_angle_fitter"],
            "Shoulder": a.series["shoulder_angle"],
            "Elbow": a.series["elbow_angle"],
        }).set_index("seconds")
        st.line_chart(df, height=280)

        with st.expander("Extra measurements (not scored)"):
            for s in r.scores:
                if s.status == "info":
                    st.write(f"**{s.label}:** {s.value:.0f}°")
        st.caption(f"Saved to {r.out_dir}")

# ---------------------------------------------------------------- history
with tab_history:
    past = history(OUTPUT)
    if not past:
        st.info("Your past analyses will appear here so you can compare before and after a change.")
    else:
        rows = []
        for d in past:
            row = {"When": d.get("created", ""), "Mode": d.get("mode", "triathlon").title(),
                   "Video": Path(d["video"]).name}
            for m in d["metrics"]:
                if m["status"] != "info":
                    row[m["label"]] = round(m["value"])
            rows.append(row)
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.caption("Change one thing at a time, re-film, and compare rows.")

# ---------------------------------------------------------------- tips
with tab_tips:
    st.markdown("""
- Put your phone on a tripod at **hip height**, exactly **side-on** to the bike, 2–3 m away.
- Get the **whole bike and rider** in frame. Landscape or portrait both work.
- Use good, even light and wear **fitted clothing**.
- Warm up, then ride **in the aero position at race effort** for at least 30 seconds.
- Keep the bike level on the trainer.
""")

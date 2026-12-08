"""Run MediaPipe pose tracking over a video and return joint positions per frame."""

from __future__ import annotations

import os

# Quiet MediaPipe/TensorFlow Lite start-up chatter.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)
MODEL_DIR = Path.home() / ".perlustro" / "models"

# MediaPipe landmark indices for each side of the body.
LANDMARKS = {
    "left": dict(shoulder=11, elbow=13, wrist=15, hip=23, knee=25, ankle=27, heel=29, foot_index=31),
    "right": dict(shoulder=12, elbow=14, wrist=16, hip=24, knee=26, ankle=28, heel=30, foot_index=32),
}
JOINTS = list(LANDMARKS["left"].keys())


@dataclass
class PoseTrack:
    """Joint positions for both body sides across the analysed frames."""

    fps: float              # frames per second of the analysed sequence (after stride)
    source_fps: float       # frames per second of the original video
    width: int
    height: int
    frame_indices: np.ndarray            # (N,) index into the source video
    xy: dict[str, dict[str, np.ndarray]]   # side -> joint -> (N, 2) pixels, NaN if missing
    visibility: dict[str, dict[str, np.ndarray]]  # side -> joint -> (N,)
    detected: np.ndarray | None = None      # (N,) bool: a person was found in the frame
    brightness: np.ndarray | None = None    # (N,) mean grey level 0-255
    sharpness: np.ndarray | None = None     # (N,) variance of Laplacian on a 360 px wide copy
    mask_area: np.ndarray | None = None     # (N,) rider silhouette area in pixels (if requested)


def ensure_model(path: Path | None = None) -> Path:
    """Return a local pose model file, downloading it once if needed."""
    if path is not None:
        return Path(path)
    target = MODEL_DIR / Path(MODEL_URL).name
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"Downloading pose model to {target} (one time only)...")
        tmp = target.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.rename(target)
    return target


def track_video(
    video_path: str | Path,
    *,
    model_path: str | Path | None = None,
    start_s: float = 0.0,
    duration_s: float | None = 20.0,
    target_fps: float = 30.0,
    progress=None,
    segmentation: bool = False,
) -> PoseTrack:
    """Track the rider's joints in `video_path`.

    Analyses `duration_s` seconds starting at `start_s` (None = to the end),
    sampling at about `target_fps`. `progress(fraction)` is called as it goes.
    """
    from mediapipe import Image, ImageFormat
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"could not open video {video_path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    stride = max(1, round(src_fps / target_fps))
    first = int(start_s * src_fps)
    last = total if duration_s is None else min(total, first + int(duration_s * src_fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(ensure_model(model_path))),
        running_mode=RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_tracking_confidence=0.5,
        output_segmentation_masks=segmentation,
    )
    rows: list[np.ndarray] = []
    idxs: list[int] = []
    masks: list[float] = []
    bright: list[float] = []
    sharp: list[float] = []
    width = height = 0
    with PoseLandmarker.create_from_options(options) as landmarker:
        i = first
        while i < last:
            ok, frame = cap.read()
            if not ok:
                break
            if (i - first) % stride == 0:
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = landmarker.detect_for_video(
                    Image(image_format=ImageFormat.SRGB, data=rgb), int(i * 1000 / src_fps)
                )
                small = cv2.cvtColor(cv2.resize(frame, (360, int(360 * height / width))), cv2.COLOR_BGR2GRAY)
                bright.append(float(small.mean()))
                sharp.append(float(cv2.Laplacian(small, cv2.CV_64F).var()))
                arr = np.full((33, 3), np.nan)
                if segmentation:
                    sm = result.segmentation_masks
                    masks.append(float((sm[0].numpy_view() > 0.5).sum()) if sm else np.nan)
                if result.pose_landmarks:
                    for k, lm in enumerate(result.pose_landmarks[0]):
                        arr[k] = (lm.x * width, lm.y * height, lm.visibility)
                rows.append(arr)
                idxs.append(i)
                if progress:
                    progress((i - first) / max(1, last - first))
            i += 1
    cap.release()
    if not rows:
        raise ValueError("no frames could be read from the video")

    data = np.stack(rows)
    xy, vis = {}, {}
    for side, joints in LANDMARKS.items():
        xy[side] = {j: data[:, k, :2] for j, k in joints.items()}
        vis[side] = {j: data[:, k, 2] for j, k in joints.items()}
    return PoseTrack(
        fps=src_fps / stride,
        source_fps=src_fps,
        width=width,
        height=height,
        frame_indices=np.array(idxs),
        xy=xy,
        visibility=vis,
        detected=~np.isnan(data[:, 0, 0]),
        brightness=np.array(bright),
        sharpness=np.array(sharp),
        mask_area=np.array(masks) if segmentation else None,
    )

"""Optional high-accuracy joints with ViTPose+ (Base), via Hugging Face transformers.

MediaPipe still runs first: it finds the rider (bounding box), the feet
(heel and toe, which ViTPose's COCO head doesn't have) and the silhouette.
ViTPose+ then re-measures shoulders, elbows, wrists, hips, knees and ankles.

On 480 hand-labelled cycling frames, ViTPose+ Base had about 3.5-4° of
scatter at the knee and hip versus 13-16° for MediaPipe Heavy
(see docs/validation.md). Needs:  pip install -r requirements-accurate.txt
First use downloads the model (about 400 MB) from Hugging Face.
"""

from __future__ import annotations

import numpy as np

MODEL_ID = "usyd-community/vitpose-plus-base"
COCO = {"shoulder": (5, 6), "elbow": (7, 8), "wrist": (9, 10), "hip": (11, 12), "knee": (13, 14), "ankle": (15, 16)}
_cache = {}


def available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
        from transformers import VitPoseForPoseEstimation  # noqa: F401
        return True
    except Exception:
        return False


def _load():
    if "model" not in _cache:
        import torch
        from transformers import AutoProcessor, VitPoseForPoseEstimation
        dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
        _cache["processor"] = AutoProcessor.from_pretrained(MODEL_ID)
        _cache["model"] = VitPoseForPoseEstimation.from_pretrained(MODEL_ID).to(dev).eval()
        _cache["device"] = dev
    return _cache["processor"], _cache["model"], _cache["device"]


def _bbox(track, i, pad=0.12):
    pts = np.array([track.xy[s][j][i] for s in ("left", "right") for j in track.xy[s]])
    pts = pts[~np.isnan(pts).any(axis=1)]
    if len(pts) < 4:
        return None
    x0, y0 = pts.min(axis=0)
    x1, y1 = pts.max(axis=0)
    w, h = x1 - x0, y1 - y0
    x0, y0 = max(0, x0 - pad * w), max(0, y0 - pad * h)
    x1, y1 = min(track.width, x1 + pad * w), min(track.height, y1 + pad * h)
    return [float(x0), float(y0), float(x1 - x0), float(y1 - y0)]


def refine(video_path, track, progress=None, batch=8):
    """Replace the main body joints in `track` with ViTPose+ estimates, in place."""
    import cv2
    import torch
    from PIL import Image

    processor, model, dev = _load()
    cap = cv2.VideoCapture(str(video_path))
    wanted = {int(f): k for k, f in enumerate(track.frame_indices)}
    first, last = int(track.frame_indices[0]), int(track.frame_indices[-1])
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    pending = []

    def flush():
        if not pending:
            return
        images = [p[1] for p in pending]
        boxes = [[p[2]] for p in pending]
        inputs = processor(images, boxes=boxes, return_tensors="pt").to(dev)
        inputs["dataset_index"] = torch.zeros(len(images), dtype=torch.long, device=dev)  # COCO head
        with torch.no_grad():
            out = model(**inputs)
        results = processor.post_process_pose_estimation(out, boxes=boxes)
        for (k, _, _), res in zip(pending, results):
            kp = res[0]["keypoints"].cpu().numpy()
            sc = res[0]["scores"].cpu().numpy()
            for joint, (li, ri) in COCO.items():
                track.xy["left"][joint][k] = kp[li]
                track.xy["right"][joint][k] = kp[ri]
                track.visibility["left"][joint][k] = sc[li]
                track.visibility["right"][joint][k] = sc[ri]
        pending.clear()

    f = first
    while f <= last:
        ok, frame = cap.read()
        if not ok:
            break
        k = wanted.get(f)
        if k is not None:
            box = _bbox(track, k)
            if box:
                pending.append((k, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), box))
            if len(pending) >= batch:
                flush()
            if progress:
                progress((f - first) / max(1, last - first))
        f += 1
    flush()
    cap.release()
    return track

import sys, json, xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np, cv2
from mediapipe import Image, ImageFormat
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import PoseLandmarker, PoseLandmarkerOptions, RunningMode

root = Path(sys.argv[1]); model = sys.argv[2]; out = sys.argv[3]
xml = ET.parse(root / "annotations.xml").getroot()
gt = {}
for tr in xml.findall('.//track[@label="person"]'):
    for sk in tr.findall("skeleton"):
        f = int(sk.get("frame")); gt.setdefault(f, {})
        for p in sk.findall("points"):
            x, y = map(float, p.get("points").split(","))
            gt[f][p.get("label")] = (x, y, int(p.get("occluded", 0)))
IDX = {"left": dict(shoulder=11, elbow=13, wrist=15, hip=23, knee=25, ankle=27, foot_index=31),
       "right": dict(shoulder=12, elbow=14, wrist=16, hip=24, knee=26, ankle=28, foot_index=32)}
opts = PoseLandmarkerOptions(base_options=BaseOptions(model_asset_path=model), running_mode=RunningMode.IMAGE, num_poses=1)
rows = []
with PoseLandmarker.create_from_options(opts) as lm:
    for f in sorted(gt):
        img = cv2.imread(str(root / "images/default" / f"frame_{f:06d}.PNG"))
        if img is None: continue
        h, w = img.shape[:2]
        res = lm.detect(Image(image_format=ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        pred = None
        if res.pose_landmarks:
            pl = res.pose_landmarks[0]
            pred = {s: {j: (pl[i].x * w, pl[i].y * h, pl[i].visibility) for j, i in d.items()} for s, d in IDX.items()}
        rows.append({"frame": f, "w": w, "h": h, "gt": gt[f], "pred": pred})
json.dump(rows, open(out, "w"))
print(len(rows))

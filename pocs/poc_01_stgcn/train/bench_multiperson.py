"""Multi-person latency benchmark with the current (aug-trained) model."""
import sys, time
from pathlib import Path
import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent.parent
sys.path.insert(0, str(ROOT))
from models.stgcn import STGCN
from data.tracker import PedestrianTracker
from utils import visualization as viz

VID = sys.argv[1] if len(sys.argv) > 1 else "video_0025"
MAXF = int(sys.argv[2]) if len(sys.argv) > 2 else 300
dev = "cuda" if torch.cuda.is_available() else "cpu"

from ultralytics import YOLO
yolo = YOLO(str(REPO_ROOT / "weights" / "yolo11n-pose.pt"))
ck = torch.load(ROOT / "checkpoints" / "jaad_best.pth", map_location="cpu", weights_only=False)
model = STGCN(); model.load_state_dict(ck["model"]); model.eval(); model.to(dev)

cap = cv2.VideoCapture(str(REPO_ROOT / "data" / "jaad" / "JAAD_clips" / f"{VID}.mp4"))
W = int(cap.get(3)); H = int(cap.get(4)); FPS_IN = cap.get(5) or 30.0
tracker = PedestrianTracker()

ret, fr = cap.read()
yolo(fr, verbose=False, device=dev, imgsz=1280, conf=0.15, classes=[0])
dummy = torch.randn(4, 3, 20, 17, 1, device=dev)
with torch.no_grad():
    for _ in range(5):
        model(dummy, return_dict=True)

t_yolo = t_track = t_stgcn = t_draw = 0.0
n_frames = 0
bucket = {}

with torch.no_grad():
    while n_frames < MAXF:
        ret, frame = cap.read()
        if not ret:
            break
        ta = time.perf_counter()
        res = yolo(frame, verbose=False, device=dev, imgsz=1280, conf=0.15, classes=[0])
        tb = time.perf_counter()

        r0 = res[0]
        if r0.boxes is not None and len(r0.boxes) and r0.keypoints is not None:
            boxes = r0.boxes.xyxy.cpu().numpy().astype(np.float32)
            scores = r0.boxes.conf.cpu().numpy().astype(np.float32)
            kps = r0.keypoints.data.cpu().numpy().astype(np.float32)
        else:
            boxes = np.zeros((0, 4), np.float32)
            scores = np.zeros((0,), np.float32)
            kps = np.zeros((0, 17, 3), np.float32)
        tc = time.perf_counter()

        active = tracker.update(boxes, scores, kps)
        td = time.perf_counter()

        probs = None; trajs = None
        n = len(active)
        if n:
            seqs = np.stack([t.get_pose_sequence() for t in active])       # (n,3,20,17)
            x = torch.from_numpy(seqs[:, :, :, :, None].copy()).to(dev)     # (n,3,20,17,1)
            out = model(x, return_dict=True)
            probs = torch.softmax(out["intent"], dim=-1)[:, 1].cpu().numpy()
            trajs = out["traj"].cpu().numpy()
        te = time.perf_counter()

        img = frame.copy()
        for i, tr in enumerate(active):
            kp_px = tr.current_keypoints[:, :2] * np.array([W, H], dtype=np.float32)
            viz.draw_pedestrian_prediction(img, tr.track_id, tr.bbox, kp_px,
                                           float(probs[i]) if probs is not None else 0.0,
                                           trajs[i] if trajs is not None else None)
        tf = time.perf_counter()

        t_yolo += tb - ta; t_track += td - tc; t_stgcn += te - td; t_draw += tf - te
        n_frames += 1
        b = bucket.setdefault(n, [0.0, 0])
        b[0] += (tf - ta) * 1000.0
        b[1] += 1

cap.release()
total_ms = (t_yolo + t_track + t_stgcn + t_draw) / n_frames * 1000.0
print(f"video: {VID}  frames: {n_frames}  input: {FPS_IN:.0f}fps {W}x{H}  device: {dev}")
print(f"mean/frame: YOLO {t_yolo/n_frames*1000:.1f}ms | track {t_track/n_frames*1000:.2f}ms | STGCN {t_stgcn/n_frames*1000:.2f}ms | draw {t_draw/n_frames*1000:.2f}ms")
print(f"pipeline total: {total_ms:.1f} ms/frame = {1000.0/total_ms:.1f} FPS")
print("total by person count:")
for n in sorted(bucket):
    ms, c = bucket[n]
    print(f"  {n} peds: {ms/c:6.1f} ms avg ({c} frames)")

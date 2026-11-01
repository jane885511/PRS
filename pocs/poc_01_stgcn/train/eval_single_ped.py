"""Single-pedestrian intent evaluation: per-frame sliding-window prob vs GT crossing flag."""
import sys, os
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import torch

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent.parent
sys.path.insert(0, str(ROOT))
from models.stgcn import STGCN

JAAD = REPO_ROOT / "data" / "jaad" / "JAAD_repo"
CLIPS = REPO_ROOT / "data" / "jaad" / "JAAD_clips"
W_OBS, FUT = 20, 16

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2-ix1), max(0, iy2-iy1); inter = iw*ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0

ckpt = torch.load(ROOT/"checkpoints"/"jaad_best.pth", map_location="cpu", weights_only=False)
model = STGCN(); model.load_state_dict(ckpt["model"]); model.eval()
dev = "cuda" if torch.cuda.is_available() else "cpu"; model.to(dev)
from ultralytics import YOLO
yolo = YOLO(str(REPO_ROOT/"weights"/"yolo11n-pose.pt"))

VIDS = ["video_0044","video_0046","video_0048","video_0239","video_0285","video_0300","video_0333"]
results = {}
for vid in VIDS:
    xf = JAAD/"annotations"/f"{vid}.xml"; clip = CLIPS/f"{vid}.mp4"
    if not (xf.exists() and clip.exists()):
        print(f"{vid}: missing"); continue
    root = ET.parse(xf).getroot()
    tracks = [t for t in root.iter("track") if t.get("label") in ("pedestrian","ped")]
    if len(tracks) != 1:
        print(f"{vid}: {len(tracks)} tracks, skip"); continue
    frames = {}
    for b in tracks[0].iter("box"):
        if b.get("outside") == "1": continue
        attrs = {c.get("name"): (c.text or "").strip() for c in b.iter("attribute")}
        frames[int(b.get("frame"))] = {"box": [float(b.get("xtl")), float(b.get("ytl")), float(b.get("xbr")), float(b.get("ybr"))],
                                       "cross": attrs.get("cross", "__undefined__")}
    fis = sorted(frames)
    if len(fis) < W_OBS + FUT:
        print(f"{vid}: track too short ({len(fis)})"); continue
    cap = cv2.VideoCapture(str(clip))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    # sequential read, cache kps for needed frames
    need = set(fis); maxf = fis[-1]; kp_cache = {}; fi = 0
    while fi <= maxf:
        ok, frame = cap.read()
        if not ok: break
        if fi in need:
            res = yolo(frame, verbose=False, device=dev, conf=0.10, classes=[0])
            kp = res[0].keypoints
            if kp is not None and len(res[0].boxes):
                boxes = res[0].boxes.xyxy.cpu().numpy()
                ks = kp.data.cpu().numpy()
                gt = frames[fi]["box"]
                best, bi = None, 0.0
                for bx, k in zip(boxes, ks):
                    v2 = iou(gt, bx)
                    if v2 > bi: bi, best = v2, k
                if best is not None and bi >= 0.5:
                    kk = best.copy(); kk[:,0] /= W; kk[:,1] /= H
                    kp_cache[fi] = kk
        fi += 1
    cap.release()
    # sliding windows: stride 5
    rows = []
    buf_x = np.zeros((1,3,W_OBS,17,1), dtype=np.float32)
    for s in range(0, len(fis)-W_OBS-FUT+1, 5):
        win = fis[s:s+W_OBS+FUT]
        if max(b-a for a,b in zip(win, win[1:])) > 3: continue
        obs, fut = win[:W_OBS], win[W_OBS:]
        if any(f not in kp_cache for f in obs): continue
        for j, f in enumerate(obs):
            kk = kp_cache[f]
            buf_x[0,0,j,:,0] = kk[:,0]; buf_x[0,1,j,:,0] = kk[:,1]; buf_x[0,2,j,:,0] = kk[:,2]
        with torch.no_grad():
            out = model(torch.from_numpy(buf_x).to(dev), return_dict=True)
            p = float(torch.softmax(out["intent"], dim=-1)[0,1].item())
        gt_now = frames[obs[-1]]["cross"] == "crossing"
        gt_future = any(frames[f]["cross"] == "crossing" for f in fut)
        rows.append((obs[-1], p, gt_now, gt_future))
    if rows:
        arr = np.array([(r[0], r[1], int(r[2]), int(r[3])) for r in rows])
        results[vid] = arr
        # future-intent accuracy at thresholds
        y = arr[:,3]; p = arr[:,1]
        acc50 = ((p>0.5).astype(int) == y).mean()
        auc = -1
        pos, neg = p[y==1], p[y==0]
        if len(pos) and len(neg):
            auc = (pos[:,None] > neg[None,:]).mean() + 0.5*(pos[:,None]==neg[None,:]).mean()
        print(f"{vid}: windows={len(arr)} frames {arr[0,0]}-{arr[-1,0]} | future-intent acc@0.5={acc50:.3f} auc={auc:.3f} | prob range {p.min():.2f}-{p.max():.2f}")

import pickle
with open(ROOT/"data"/"single_ped_eval.pkl","wb") as f:
    pickle.dump(results, f)
print("saved single_ped_eval.pkl")

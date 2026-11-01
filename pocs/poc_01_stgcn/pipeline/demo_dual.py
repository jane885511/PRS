"""Dual-YOLO demo: pedestrian intent pipeline + general detection (vehicles/obstacles).
Pedestrians: neutral overlay (bbox + skeleton + trajectory + p(cross) badge).
Vehicles/riders: gray-blue box + class label + confidence.
Run: python pipeline/demo_dual.py --video <mp4> --output <mp4>
"""
import argparse, sys, time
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
from ultralytics import YOLO

# COCO vehicle/rideable classes of interest
VEH_IDS = {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
VEH_COLOR = (255, 160, 60)  # BGR gray-blue-ish
FPS_CAP = 30.0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "jaad_best.pth"))
    ap.add_argument("--output", required=True)
    ap.add_argument("--conf", type=float, default=0.15)
    ap.add_argument("--veh-conf", type=float, default=0.35)
    args = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    yolo = YOLO(str(REPO_ROOT / "weights" / "yolo11n-pose.pt"))
    det = YOLO(str(REPO_ROOT / "weights" / "yolo11n.pt"))
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model = STGCN(); model.load_state_dict(ck["model"]); model.eval(); model.to(dev)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print("cannot open video"); return
    W = int(cap.get(3)); H = int(cap.get(4))
    fps = min(cap.get(5) or 30.0, FPS_CAP)
    vw = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    tracker = PedestrianTracker()

    n_done = 0; t_pose = t_det = t_stgcn = 0.0
    with torch.no_grad():
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            r = yolo(frame, verbose=False, device=dev, imgsz=1280, conf=args.conf, classes=[0])
            t0 = time.perf_counter()
            r0 = r[0]
            if r0.boxes is not None and len(r0.boxes) and r0.keypoints is not None:
                boxes_raw = r0.boxes.xyxy.cpu().numpy().astype(np.float32)
                scores_raw = r0.boxes.conf.cpu().numpy().astype(np.float32)
                kps_raw = r0.keypoints.data.cpu().numpy().astype(np.float32)
                # Ghost-detection gate: low-conf YOLO boxes often have degenerate keypoints
                # (all joints at ~0,0). They poison tracks and produce flying trajectory lines.
                vis = kps_raw[:, :, 2].mean(axis=1)          # mean keypoint confidence
                spread_x = kps_raw[:, :, 0].max(axis=1) - kps_raw[:, :, 0].min(axis=1)
                spread_y = kps_raw[:, :, 1].max(axis=1) - kps_raw[:, :, 1].min(axis=1)
                good = (vis >= 0.30) & (spread_x > 5) & (spread_y > 5)
                boxes = boxes_raw[good]
                scores = scores_raw[good]
                kps = kps_raw[good]
                # normalize keypoints for the model/tracker (training distribution) — keep pixels for drawing
                kps_norm = kps.copy()
                kps_norm[:, :, 0] /= W
                kps_norm[:, :, 1] /= H
            else:
                boxes = np.zeros((0, 4), np.float32); scores = np.zeros((0,), np.float32)
                kps = np.zeros((0, 17, 3), np.float32)
                kps_norm = kps
            t1 = time.perf_counter()

            # vehicle detection every OTHER frame (half-rate; cars are big & tracked by motion)
            veh_boxes = []
            if n_done % 2 == 0:
                rd = det(frame, verbose=False, device=dev, imgsz=640, conf=args.veh_conf)
                rd0 = rd[0]
                if rd0.boxes is not None and len(rd0.boxes):
                    for b, c, ci in zip(rd0.boxes.xyxy.cpu().numpy(),
                                        rd0.boxes.conf.cpu().numpy(),
                                        rd0.boxes.cls.cpu().numpy().astype(int)):
                        if ci not in VEH_IDS:
                            continue
                        # skip ego-hood artifact: box mostly in bottom-center region
                        x1e, y1e, x2e, y2e = b
                        cy_box = (y1e + y2e) / 2
                        cx_box = (x1e + x2e) / 2
                        if cy_box > H * 0.78 and H * 0.25 < cx_box < W * 0.75:
                            continue
                        veh_boxes.append((b, float(c), VEH_IDS[ci]))
            t2 = time.perf_counter()

            active = tracker.update(boxes, scores, kps_norm)
            probs = None; trajs = None
            if active:
                seqs = np.stack([t.get_pose_sequence() for t in active])
                x = torch.from_numpy(seqs[:, :, :, :, None].copy()).to(dev)
                out = model(x, return_dict=True)
                probs = torch.softmax(out["intent"], dim=-1)[:, 1].cpu().numpy()
                trajs = out["traj"].cpu().numpy()
            t3 = time.perf_counter()

            img = frame.copy()
            for b, c, name in veh_boxes:
                x1, y1, x2, y2 = map(int, b)
                cv2.rectangle(img, (x1, y1), (x2, y2), VEH_COLOR, 2, cv2.LINE_AA)
                cv2.putText(img, f"{name} {c:.0%}", (x1, max(14, y1 - 6)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, VEH_COLOR, 1, cv2.LINE_AA)
            for i, tr in enumerate(active):
                kp_now = tr.current_keypoints
                # current_keypoints are ALREADY normalized (tracker stores normalized kps) — do NOT divide again
                hip = kp_now[[11, 12], :2].mean(axis=0)
                # Anchor the trajectory to the person: the model outputs ABSOLUTE hip coords but
                # anchoring is only implicitly learned — traj[0] routinely lands 150-400px away.
                # Convert to relative displacement from the current hip: keeps predicted
                # direction/shape, pins the line's start ON the pedestrian.
                if trajs is not None:
                    traj_rel = trajs[i] - trajs[i][0] + hip
                    traj_ok = 0.0 <= hip[0] <= 1.0 and 0.0 <= hip[1] <= 1.0
                else:
                    traj_rel = None
                    traj_ok = False
                viz.draw_pedestrian_prediction(img, tr.track_id, tr.bbox, kp_now,
                                               float(probs[i]) if probs is not None else 0.0,
                                               traj_rel if traj_ok else None)
            t4 = time.perf_counter()
            t_pose += t1 - t0; t_det += t2 - t1; t_stgcn += t3 - t2
            vw.write(img); n_done += 1

    cap.release(); vw.release()
    if n_done:
        print(f"frames: {n_done} | pose {t_pose/n_done*1000:.1f}ms | veh-det {t_det/n_done*1000:.1f}ms (half-rate) | stgcn+track {t_stgcn/n_done*1000:.2f}ms")
    print("saved:", args.output)

if __name__ == "__main__":
    main()

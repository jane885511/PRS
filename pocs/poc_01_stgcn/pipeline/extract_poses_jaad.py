"""Extract per-pedestrian pose sequences from JAAD (CVAT XML) + YOLO11n-pose.

Each JAAD track: boxes with per-frame attributes (action, cross, ...).
Sample = sliding window: 20 observed frames + 16 future frames.
  intent label = 1 if track's 'cross' == 'crossing' at ANY frame in [t_end, t_end+16]
                 else 0. (Frames where cross is not-crossing in the future = 0.)
  future trajectory = hip (mean of joints 11,12) normalized (x,y) for the 16 future frames.

Outputs data/jaad_poses/{split}/{video}_{trackidx}.npz:
  poses (20,17,3) float32, intent int, future (16,2) float32, t_end int
"""
import argparse, os, sys, xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = PROJECT_ROOT.parent.parent
JAAD = REPO_ROOT / "data" / "jaad" / "JAAD_repo"
CLIPS = REPO_ROOT / "data" / "jaad" / "JAAD_clips"
OUT = REPO_ROOT / "data" / "jaad_poses"
W_OBS, FUT = 20, 16

def iou(a, b):
    ix1,iy1 = max(a[0],b[0]), max(a[1],b[1]); ix2,iy2 = min(a[2],b[2]), min(a[3],b[3])
    iw,ih = max(0,ix2-ix1), max(0,iy2-iy1); inter = iw*ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua>0 else 0.0

def load_tracks(xml_path):
    root = ET.parse(xml_path).getroot()
    tracks = []
    for tr in root.iter("track"):
        if tr.get("label") not in ("pedestrian","ped"): continue
        frames = {}
        for b in tr.iter("box"):
            if b.get("outside") == "1": continue
            attrs = {c.get("name"): (c.text or "").strip() for c in b.iter("attribute")}
            fi = int(b.get("frame"))
            frames[fi] = {
                "box": [float(b.get("xtl")), float(b.get("ytl")), float(b.get("xbr")), float(b.get("ybr"))],
                "cross": attrs.get("cross","__undefined__"),
            }
        if len(frames) >= W_OBS + FUT:
            tracks.append(frames)
    return tracks

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["train","val","test","all"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(REPO_ROOT / "weights" / "yolo11n-pose.pt"))
    splits = ["train","val","test"] if args.split=="all" else [args.split]
    for split in splits:
        videos = (JAAD/"split_ids"/"default"/f"{split}.txt").read_text().split()
        outdir = OUT/split; outdir.mkdir(parents=True, exist_ok=True)
        n_samples = 0
        for vi, video in enumerate(videos):
            out_f = outdir/f"{video}.npz"
            if out_f.exists(): continue
            clip = CLIPS/f"{video}.mp4"
            xml_f = JAAD/"annotations"/f"{video}.xml"
            if not (clip.exists() and xml_f.exists()):
                continue
            tracks = load_tracks(xml_f)
            if not tracks: continue
            need = sorted({fi for t in tracks for fi in t})
            cap = cv2.VideoCapture(str(clip))
            H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); Wd = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            cache = {}
            need_set = set(need); max_need = max(need)
            fi = 0
            while fi <= max_need:
                ok, frame = cap.read()
                if not ok: break
                if fi in need_set:
                    res = model(frame, verbose=False, device=args.device, conf=0.25, classes=[0])
                    dets = []
                    kp = res[0].keypoints
                    if kp is not None and len(res[0].boxes):
                        for box, k in zip(res[0].boxes.xyxy.cpu().numpy(), kp.data.cpu().numpy()):
                            k = k.copy(); k[:,0]/=Wd; k[:,1]/=H
                            dets.append((box.tolist(), k))
                    cache[fi] = dets
                fi += 1
            cap.release()
            samples = {}
            for ti, frames in enumerate(tracks):
                fis = sorted(frames)
                for s in range(0, len(fis)-W_OBS-FUT+1):
                    win = fis[s:s+W_OBS+FUT]
                    # require consecutive-ish frames (gap<=3) so the window is temporally coherent
                    if max(b-a for a,b in zip(win, win[1:])) > 3: continue
                    obs = win[:W_OBS]; fut = win[W_OBS:]
                    # label: crossing at any point in future window
                    label = 1 if any(frames[fi]["cross"]=="crossing" for fi in fut) else 0
                    # per-frame matched keypoints
                    pose_seq, fut_hip, ok_all = [], [], True
                    for fi in obs:
                        gt = frames[fi]["box"]; best=None; bi=0.0
                        for box,k in cache.get(fi,[]):
                            v=iou(gt,box)
                            if v>bi: bi, best = v, k
                        if best is None or bi < 0.5: ok_all=False; break
                        pose_seq.append(best)
                    if not ok_all: continue
                    for fi in fut:
                        gt = frames[fi]["box"]; best=None; bi=0.0
                        for box,k in cache.get(fi,[]):
                            v=iou(gt,box)
                            if v>bi: bi, best = v, k
                        if best is None or bi < 0.5: ok_all=False; break
                        hip = best[[11,12],:2].mean(axis=0)
                        fut_hip.append(hip)
                    if not ok_all: continue
                    samples[f"{video}_t{ti}_s{s}"] = {
                        "poses": np.array(pose_seq, dtype=np.float32),
                        "intent": np.int64(label),
                        "future": np.array(fut_hip, dtype=np.float32),
                        "t_end": np.int64(obs[-1]),
                    }
            if samples:
                np.savez_compressed(out_f, **samples)
                n_samples += len(samples)
                print(f"[{split} {vi+1}/{len(videos)}] {video}: tracks={len(tracks)} samples={len(samples)}", flush=True)
            else:
                print(f"[{split} {vi+1}/{len(videos)}] {video}: tracks={len(tracks)} samples=0", flush=True)
        print(f"[{split}] total samples={n_samples}")

if __name__ == "__main__":
    main()

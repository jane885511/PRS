"""JAAD pose extraction v2 — sequential streaming, detached-safe, resumable.

Windows run:
  python pipeline/extract_poses_jaad_v2.py --split all --device cuda
Each video -> data/jaad_poses/{split}/{video}.npz (skip if exists).
Sample: 20 obs frames + 16 future; intent=1 if 'crossing' in future window;
future = hip (joints 11,12 mean) per frame, normalized.
"""
import argparse, time, xml.etree.ElementTree as ET
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent.parent
JAAD = REPO_ROOT / "data" / "jaad" / "JAAD_repo"
CLIPS = REPO_ROOT / "data" / "jaad" / "JAAD_clips"
OUT = REPO_ROOT / "data" / "jaad_poses"
W_OBS, FUT = 20, 16

def iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1]); ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1); inter = iw * ih
    ua = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter/ua if ua > 0 else 0.0

def load_tracks(xml_path):
    tracks = []
    for tr in ET.parse(xml_path).getroot().iter("track"):
        if tr.get("label") not in ("pedestrian", "ped"):
            continue
        frames = {}
        for b in tr.iter("box"):
            if b.get("outside") == "1":
                continue
            attrs = {c.get("name"): (c.text or "").strip() for c in b.iter("attribute")}
            fi = int(b.get("frame"))
            frames[fi] = {"box": [float(b.get("xtl")), float(b.get("ytl")),
                                  float(b.get("xbr")), float(b.get("ybr"))],
                          "cross": attrs.get("cross", "__undefined__")}
        if len(frames) >= W_OBS + FUT:
            tracks.append(frames)
    return tracks

def process_video(video, model, device):
    clip, xml_f = CLIPS/f"{video}.mp4", JAAD/"annotations"/f"{video}.xml"
    if not (clip.exists() and xml_f.exists()):
        return None
    tracks = load_tracks(xml_f)
    if not tracks:
        return {}
    need = sorted({fi for t in tracks for fi in t})
    need_set, max_need = set(need), need[-1]
    cap = cv2.VideoCapture(str(clip))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    cache = {}
    fi = 0
    while fi <= max_need:
        ok, frame = cap.read()
        if not ok:
            break
        if fi in need_set:
            res = model(frame, verbose=False, device=device, conf=0.25, classes=[0])
            dets = []
            kp = res[0].keypoints
            if kp is not None and len(res[0].boxes):
                for box, k in zip(res[0].boxes.xyxy.cpu().numpy(), kp.data.cpu().numpy()):
                    k = k.copy(); k[:,0] /= W; k[:,1] /= H
                    dets.append((box.tolist(), k))
            cache[fi] = dets
        fi += 1
    cap.release()
    samples = {}
    for ti, frames in enumerate(tracks):
        fis = sorted(frames)
        for s in range(0, len(fis)-W_OBS-FUT+1):
            win = fis[s:s+W_OBS+FUT]
            if max(b-a for a, b in zip(win, win[1:])) > 3:
                continue
            obs, fut = win[:W_OBS], win[W_OBS:]
            label = 1 if any(frames[f]["cross"] == "crossing" for f in fut) else 0
            pose_seq, fut_hip, ok_all = [], [], True
            for f in obs:
                gt = frames[f]["box"]; best, bi = None, 0.0
                for box, k in cache.get(f, []):
                    v = iou(gt, box)
                    if v > bi: bi, best = v, k
                if best is None or bi < 0.5: ok_all = False; break
                pose_seq.append(best)
            if not ok_all: continue
            for f in fut:
                gt = frames[f]["box"]; best, bi = None, 0.0
                for box, k in cache.get(f, []):
                    v = iou(gt, box)
                    if v > bi: bi, best = v, k
                if best is None or bi < 0.5: ok_all = False; break
                fut_hip.append(best[[11, 12], :2].mean(axis=0))
            if not ok_all: continue
            samples[f"{video}_t{ti}_s{s}"] = {
                "poses": np.array(pose_seq, dtype=np.float32),
                "intent": np.int64(label),
                "future": np.array(fut_hip, dtype=np.float32),
                "t_end": np.int64(obs[-1])}
    return samples

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="all", choices=["train", "val", "test", "all"])
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    from ultralytics import YOLO
    model = YOLO(str(REPO_ROOT / "weights" / "yolo11n-pose.pt"))
    t0 = time.time()
    for split in (["train", "val", "test"] if args.split == "all" else [args.split]):
        videos = (JAAD/"split_ids"/"default"/f"{split}.txt").read_text().split()
        outdir = OUT/split; outdir.mkdir(parents=True, exist_ok=True)
        n = 0
        for vi, video in enumerate(videos):
            out_f = outdir/f"{video}.npz"
            if out_f.exists():
                continue
            ts = time.time()
            samples = process_video(video, model, args.device)
            if samples is None:
                print(f"[{split} {vi+1}/{len(videos)}] {video} MISSING", flush=True); continue
            if samples:
                np.savez_compressed(out_f, **samples); n += len(samples)
            print(f"[{split} {vi+1}/{len(videos)}] {video}: {len(samples)} samples ({time.time()-ts:.0f}s)", flush=True)
        print(f"[{split}] DONE samples={n} elapsed={time.time()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()

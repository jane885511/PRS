"""Benchmark YOLO11n-pose latency & pedestrian recall across ROI/precision modes on 1080p videos."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from ultralytics import YOLO

REPO_ROOT = Path(__file__).resolve().parents[3]
WEIGHT_PATH = REPO_ROOT / "weights" / "yolo11n-pose.pt"
OUTPUT_JSON = REPO_ROOT / "pocs" / "poc_01_stgcn" / "output" / "bench_roi_modes.json"

VIDEO_GROUPS: Dict[str, List[Path]] = {
    "sample_videos": [
        REPO_ROOT / "data" / "sample_videos" / "tjumeno_intersection.webm",
        REPO_ROOT / "data" / "sample_videos" / "tjumeno_herzen.webm",
        REPO_ROOT / "data" / "sample_videos" / "yongedundas_scramble.webm",
    ],
    "jaad_dashcam": [
        REPO_ROOT / "data" / "jaad" / "JAAD_clips" / "video_0001.mp4",
        REPO_ROOT / "data" / "jaad" / "JAAD_clips" / "video_0048.mp4",
        REPO_ROOT / "data" / "jaad" / "JAAD_clips" / "video_0300.mp4",
    ],
}

SAMPLE_FRAMES_PER_VIDEO = 60
WARMUP_FRAMES = 15
CONF_THRESH = 0.15
IOU_MATCH_THRESH = 0.50
RELIABLE_HEIGHT_PX = 118.0


def load_evenly_sampled_frames(video_path: Path, max_frames: int = SAMPLE_FRAMES_PER_VIDEO) -> Tuple[List[np.ndarray], int, int]:
    """Decode up to `max_frames` evenly spaced BGR frames from a video into RAM."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if total <= 0:
        frames: List[np.ndarray] = []
        while len(frames) < max_frames:
            ok, fr = cap.read()
            if not ok:
                break
            frames.append(fr)
        cap.release()
        return frames, w, h

    indices = np.linspace(0, max(total - 1, 0), min(max_frames, total), dtype=int)
    target_set = set(indices.tolist())
    frames = []
    idx = 0
    max_idx = int(indices[-1]) if len(indices) else -1
    while idx <= max_idx:
        ok, fr = cap.read()
        if not ok:
            break
        if idx in target_set:
            frames.append(fr)
        idx += 1
    cap.release()
    return frames, w, h


def apply_ghost_gate(
    boxes: np.ndarray, scores: np.ndarray, kps: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Filter degenerate skeletons per docs/02 step 4.3."""
    if len(boxes) == 0:
        return boxes, scores, kps
    vis = kps[:, :, 2].mean(axis=1)
    spread_x = kps[:, :, 0].max(axis=1) - kps[:, :, 0].min(axis=1)
    spread_y = kps[:, :, 1].max(axis=1) - kps[:, :, 1].min(axis=1)
    good = (vis >= 0.30) & (spread_x > 5.0) & (spread_y > 5.0)
    return boxes[good], scores[good], kps[good]


def extract_raw(res: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract (boxes, scores, keypoints) numpy arrays from one Ultralytics Results object."""
    if res.boxes is not None and len(res.boxes) > 0 and res.keypoints is not None:
        boxes = res.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = res.boxes.conf.cpu().numpy().astype(np.float32)
        kps = res.keypoints.data.cpu().numpy().astype(np.float32)
        return boxes, scores, kps
    return (
        np.zeros((0, 4), dtype=np.float32),
        np.zeros((0,), dtype=np.float32),
        np.zeros((0, 17, 3), dtype=np.float32),
    )


def infer_full(
    model: YOLO, frame: np.ndarray, imgsz: int, half: bool, device: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    res = model(frame, verbose=False, device=device, imgsz=imgsz, conf=CONF_THRESH, classes=[0], half=half)
    r0 = res[0]
    boxes, scores, kps = extract_raw(r0)
    boxes, scores, kps = apply_ghost_gate(boxes, scores, kps)
    infer_ms = float(r0.speed.get("inference", 0.0))
    return boxes, scores, kps, infer_ms, 0


def infer_hband(
    model: YOLO, frame: np.ndarray, imgsz: int, half: bool, device: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    h = frame.shape[0]
    y0 = int(0.25 * h)
    y1 = int(0.85 * h)
    crop = np.ascontiguousarray(frame[y0:y1, :])
    res = model(crop, verbose=False, device=device, imgsz=imgsz, conf=CONF_THRESH, classes=[0], half=half)
    r0 = res[0]
    boxes, scores, kps = extract_raw(r0)
    if len(boxes) > 0:
        boxes[:, [1, 3]] += y0
        kps[:, :, 1] += y0
    boxes, scores, kps = apply_ghost_gate(boxes, scores, kps)
    infer_ms = float(r0.speed.get("inference", 0.0))
    return boxes, scores, kps, infer_ms, 0


def infer_side_hstack(
    model: YOLO, frame: np.ndarray, imgsz: int, half: bool, device: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    w = frame.shape[1]
    x_l = int(0.30 * w)
    x_r = int(0.70 * w)
    gap = x_r - x_l
    stitched = np.ascontiguousarray(np.hstack([frame[:, :x_l], frame[:, x_r:]]))
    res = model(stitched, verbose=False, device=device, imgsz=imgsz, conf=CONF_THRESH, classes=[0], half=half)
    r0 = res[0]
    boxes, scores, kps = extract_raw(r0)
    seam_crossed = 0
    if len(boxes) > 0:
        seam_crossed = int(np.sum((boxes[:, 0] < x_l) & (boxes[:, 2] > x_l)))
        cx = 0.5 * (boxes[:, 0] + boxes[:, 2])
        right_mask = cx >= x_l
        boxes[right_mask, 0] += gap
        boxes[right_mask, 2] += gap
        kp_right = kps[:, :, 0] >= x_l
        kps[:, :, 0] = np.where(kp_right, kps[:, :, 0] + gap, kps[:, :, 0])
    boxes, scores, kps = apply_ghost_gate(boxes, scores, kps)
    infer_ms = float(r0.speed.get("inference", 0.0))
    return boxes, scores, kps, infer_ms, seam_crossed


def infer_side_batch2(
    model: YOLO, frame: np.ndarray, imgsz: int, half: bool, device: str
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float, int]:
    w = frame.shape[1]
    x_l = int(0.30 * w)
    x_r = int(0.70 * w)
    left_crop = np.ascontiguousarray(frame[:, :x_l])
    right_crop = np.ascontiguousarray(frame[:, x_r:])
    res = model([left_crop, right_crop], verbose=False, device=device, imgsz=imgsz, conf=CONF_THRESH, classes=[0], half=half)
    b0, s0, k0 = extract_raw(res[0])
    b1, s1, k1 = extract_raw(res[1])
    if len(b1) > 0:
        b1[:, [0, 2]] += x_r
        k1[:, :, 0] += x_r
    boxes = np.concatenate([b0, b1], axis=0) if (len(b0) + len(b1)) > 0 else np.zeros((0, 4), dtype=np.float32)
    scores = np.concatenate([s0, s1], axis=0) if (len(s0) + len(s1)) > 0 else np.zeros((0,), dtype=np.float32)
    kps = np.concatenate([k0, k1], axis=0) if (len(k0) + len(k1)) > 0 else np.zeros((0, 17, 3), dtype=np.float32)
    boxes, scores, kps = apply_ghost_gate(boxes, scores, kps)
    infer_ms = float(res[0].speed.get("inference", 0.0)) + float(res[1].speed.get("inference", 0.0))
    return boxes, scores, kps, infer_ms, 0


MODES: List[Dict[str, Any]] = [
    {"name": "full_1280_fp32", "fn": infer_full, "imgsz": 1280, "half": False},
    {"name": "full_1280_fp16", "fn": infer_full, "imgsz": 1280, "half": True},
    {"name": "hband_1280_fp32", "fn": infer_hband, "imgsz": 1280, "half": False},
    {"name": "hband_1280_fp16", "fn": infer_hband, "imgsz": 1280, "half": True},
    {"name": "full_640_fp16", "fn": infer_full, "imgsz": 640, "half": True},
    {"name": "side_hstack_fp16", "fn": infer_side_hstack, "imgsz": 768, "half": True},
    {"name": "side_batch2_fp16", "fn": infer_side_batch2, "imgsz": 736, "half": True},
]


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between (Na, 4) and (Nb, 4) xyxy boxes."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    inter = np.maximum(0.0, ix2 - ix1) * np.maximum(0.0, iy2 - iy1)
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    union = area_a + area_b - inter
    return np.where(union > 0.0, inter / np.maximum(union, 1e-6), 0.0)


def greedy_match(boxes_gt: np.ndarray, boxes_pred: np.ndarray, iou_thresh: float = IOU_MATCH_THRESH) -> List[Tuple[int, int]]:
    """Greedy 1-to-1 matching by descending IoU."""
    if len(boxes_gt) == 0 or len(boxes_pred) == 0:
        return []
    iou = compute_iou_matrix(boxes_gt, boxes_pred)
    pairs: List[Tuple[float, int, int]] = []
    for i in range(iou.shape[0]):
        for j in range(iou.shape[1]):
            if iou[i, j] >= iou_thresh:
                pairs.append((float(iou[i, j]), i, j))
    pairs.sort(reverse=True)
    used_gt = set()
    used_pred = set()
    matches: List[Tuple[int, int]] = []
    for _, i, j in pairs:
        if i not in used_gt and j not in used_pred:
            used_gt.add(i)
            used_pred.add(j)
            matches.append((i, j))
    return matches


def capture_tensor_shape(model: YOLO, fn: Callable[..., Any], sample_frame: np.ndarray, imgsz: int, half: bool, device: str) -> List[int]:
    """Capture the exact network input tensor shape via forward_pre_hook."""
    captured: List[int] = []

    def _hook(_mod: Any, inputs: Tuple[Any, ...]) -> None:
        if inputs and isinstance(inputs[0], torch.Tensor) and not captured:
            captured.extend(list(inputs[0].shape))

    handle = model.model.register_forward_pre_hook(_hook)
    try:
        fn(model, sample_frame, imgsz, half, device)
    finally:
        handle.remove()
    return captured


def run_mode_on_frames(
    model: YOLO,
    mode_cfg: Dict[str, Any],
    frames: List[np.ndarray],
    device: str,
) -> Dict[str, Any]:
    fn = mode_cfg["fn"]
    imgsz = mode_cfg["imgsz"]
    half = mode_cfg["half"]

    shape = capture_tensor_shape(model, fn, frames[0], imgsz, half, device)

    for i in range(min(WARMUP_FRAMES, len(frames))):
        fn(model, frames[i % len(frames)], imgsz, half, device)
    if device == "cuda":
        torch.cuda.synchronize()

    e2e_ms: List[float] = []
    infer_ms_list: List[float] = []
    detections: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    seam_crossed_total = 0

    for fr in frames:
        if device == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        boxes, scores, kps, infer_ms, seam_crossed = fn(model, fr, imgsz, half, device)
        if device == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        e2e_ms.append((t1 - t0) * 1000.0)
        infer_ms_list.append(infer_ms)
        detections.append((boxes, scores, kps))
        seam_crossed_total += seam_crossed

    return {
        "tensor_shape": shape,
        "e2e_ms": e2e_ms,
        "infer_ms": infer_ms_list,
        "detections": detections,
        "seam_crossed": seam_crossed_total,
    }


def init_acc() -> Dict[str, Any]:
    return {
        "frames": 0,
        "e2e_ms": [],
        "infer_ms": [],
        "base_total": 0,
        "matched_total": 0,
        "base_reliable": 0,
        "matched_reliable": 0,
        "base_center": 0,
        "matched_center": 0,
        "kp_l2_sum": 0.0,
        "kp_l2_count": 0,
        "extra_unmatched": 0,
        "seam_crossed": 0,
        "tensor_shape": None,
    }


def accumulate_video_metrics(
    acc: Dict[str, Any],
    base_dets: List[Tuple[np.ndarray, np.ndarray, np.ndarray]],
    mode_res: Dict[str, Any],
    frame_w: int,
) -> None:
    acc["frames"] += len(base_dets)
    acc["e2e_ms"].extend(mode_res["e2e_ms"])
    acc["infer_ms"].extend(mode_res["infer_ms"])
    acc["seam_crossed"] += mode_res["seam_crossed"]
    if acc["tensor_shape"] is None:
        acc["tensor_shape"] = mode_res["tensor_shape"]

    x_l = 0.30 * frame_w
    x_r = 0.70 * frame_w

    for (b_gt, _s_gt, k_gt), (b_pr, _s_pr, k_pr) in zip(base_dets, mode_res["detections"]):
        matches = greedy_match(b_gt, b_pr, IOU_MATCH_THRESH)
        matched_gt_idx = {i for i, _ in matches}
        matched_pr_idx = {j for _, j in matches}

        acc["base_total"] += len(b_gt)
        acc["matched_total"] += len(matches)
        acc["extra_unmatched"] += max(0, len(b_pr) - len(matched_pr_idx))

        if len(b_gt) > 0:
            heights = b_gt[:, 3] - b_gt[:, 1]
            cxs = 0.5 * (b_gt[:, 0] + b_gt[:, 2])
            rel_mask = heights >= RELIABLE_HEIGHT_PX
            ctr_mask = (cxs >= x_l) & (cxs <= x_r)
            acc["base_reliable"] += int(np.sum(rel_mask))
            acc["base_center"] += int(np.sum(ctr_mask))
            for i in matched_gt_idx:
                if rel_mask[i]:
                    acc["matched_reliable"] += 1
                if ctr_mask[i]:
                    acc["matched_center"] += 1

        for i, j in matches:
            valid_kp = k_gt[i, :, 2] >= 0.30
            if np.any(valid_kp):
                diffs = k_pr[j, valid_kp, :2] - k_gt[i, valid_kp, :2]
                dists = np.linalg.norm(diffs, axis=1)
                acc["kp_l2_sum"] += float(np.sum(dists))
                acc["kp_l2_count"] += int(np.sum(valid_kp))


def summarize_acc(acc: Dict[str, Any], baseline_mean_ms: float) -> Dict[str, Any]:
    e2e = np.array(acc["e2e_ms"], dtype=np.float64)
    inf = np.array(acc["infer_ms"], dtype=np.float64)
    mean_ms = float(np.mean(e2e)) if len(e2e) else 0.0
    shape = acc["tensor_shape"] or [0, 0, 0, 0]
    b, _, h_in, w_in = (shape + [0, 0, 0, 0])[:4]
    mp = (b * h_in * w_in) / 1e6
    return {
        "frames": acc["frames"],
        "tensor_shape": shape,
        "input_mp": round(mp, 3),
        "mean_ms": round(mean_ms, 2),
        "p50_ms": round(float(np.percentile(e2e, 50)), 2) if len(e2e) else 0.0,
        "p95_ms": round(float(np.percentile(e2e, 95)), 2) if len(e2e) else 0.0,
        "infer_ms": round(float(np.mean(inf)), 2) if len(inf) else 0.0,
        "speedup_vs_fp32": round(baseline_mean_ms / mean_ms, 2) if mean_ms > 0 else 0.0,
        "base_total": acc["base_total"],
        "recall_all": round(acc["matched_total"] / acc["base_total"], 4) if acc["base_total"] else None,
        "base_reliable": acc["base_reliable"],
        "recall_reliable": round(acc["matched_reliable"] / acc["base_reliable"], 4) if acc["base_reliable"] else None,
        "base_center": acc["base_center"],
        "center_pct": round(acc["base_center"] / acc["base_total"], 4) if acc["base_total"] else None,
        "recall_center": round(acc["matched_center"] / acc["base_center"], 4) if acc["base_center"] else None,
        "kp_mean_l2_px": round(acc["kp_l2_sum"] / acc["kp_l2_count"], 2) if acc["kp_l2_count"] else None,
        "extra_unmatched": acc["extra_unmatched"],
        "seam_crossed": acc["seam_crossed"],
    }


def print_table(title: str, rows: Dict[str, Dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Mode':<18} {'Shape':<15} {'MP':>5} {'Mean':>7} {'p95':>7} {'Infer':>7} {'Spd':>5} "
        f"{'RecAll':>7} {'Rec118':>7} {'RecCtr':>7} {'KP_L2':>6} {'Extra':>6} {'Seam':>5}"
    )
    print(header)
    print("-" * len(header))
    for name, s in rows.items():
        sh = "x".join(str(x) for x in s["tensor_shape"]) if s["tensor_shape"] else "-"
        ra = f"{s['recall_all']*100:6.1f}%" if s["recall_all"] is not None else "    N/A"
        rr = f"{s['recall_reliable']*100:6.1f}%" if s["recall_reliable"] is not None else "    N/A"
        rc = f"{s['recall_center']*100:6.1f}%" if s["recall_center"] is not None else "    N/A"
        kp = f"{s['kp_mean_l2_px']:6.2f}" if s["kp_mean_l2_px"] is not None else "   N/A"
        print(
            f"{name:<18} {sh:<15} {s['input_mp']:>5.2f} {s['mean_ms']:>6.2f}ms {s['p95_ms']:>6.2f}ms "
            f"{s['infer_ms']:>6.2f} {s['speedup_vs_fp32']:>4.2f}x {ra:>7} {rr:>7} {rc:>7} "
            f"{kp:>6} {s['extra_unmatched']:>6} {s['seam_crossed']:>5}"
        )


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for this benchmark.")
    device = "cuda"
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | PyTorch: {torch.__version__} | Weights: {WEIGHT_PATH.name}")

    # Separate model instances so FP16 weights never leak into FP32 modes.
    models_by_mode: Dict[str, YOLO] = {}
    for m in MODES:
        models_by_mode[m["name"]] = YOLO(str(WEIGHT_PATH))

    group_accs: Dict[str, Dict[str, Dict[str, Any]]] = {
        g: {m["name"]: init_acc() for m in MODES} for g in VIDEO_GROUPS
    }
    overall_accs: Dict[str, Dict[str, Any]] = {m["name"]: init_acc() for m in MODES}
    video_info: List[Dict[str, Any]] = []

    for group_name, paths in VIDEO_GROUPS.items():
        for vp in paths:
            frames, w, h = load_evenly_sampled_frames(vp, SAMPLE_FRAMES_PER_VIDEO)
            print(f"[{group_name}] {vp.name}: {len(frames)} frames ({w}x{h})")
            if not frames:
                raise RuntimeError(f"No frames decoded from {vp}")

            mode_outputs: Dict[str, Dict[str, Any]] = {}
            with torch.no_grad():
                for m in MODES:
                    mname = m["name"]
                    mode_outputs[mname] = run_mode_on_frames(models_by_mode[mname], m, frames, device)

            base_dets = mode_outputs["full_1280_fp32"]["detections"]
            base_count = sum(len(b) for b, _, _ in base_dets)
            if base_count == 0:
                raise RuntimeError(f"Zero baseline detections on {vp.name}; choose a video with pedestrians.")
            video_info.append(
                {
                    "group": group_name,
                    "video": vp.name,
                    "frames": len(frames),
                    "resolution": f"{w}x{h}",
                    "baseline_ped_dets": int(base_count),
                }
            )

            for m in MODES:
                mname = m["name"]
                accumulate_video_metrics(group_accs[group_name][mname], base_dets, mode_outputs[mname], w)
                accumulate_video_metrics(overall_accs[mname], base_dets, mode_outputs[mname], w)

    summary_payload: Dict[str, Any] = {
        "gpu": gpu_name,
        "torch": torch.__version__,
        "weights": WEIGHT_PATH.name,
        "conf_thresh": CONF_THRESH,
        "iou_match_thresh": IOU_MATCH_THRESH,
        "reliable_height_px": RELIABLE_HEIGHT_PX,
        "videos": video_info,
        "groups": {},
        "overall": {},
    }

    overall_base_ms = float(np.mean(overall_accs["full_1280_fp32"]["e2e_ms"]))
    for m in MODES:
        mname = m["name"]
        summary_payload["overall"][mname] = summarize_acc(overall_accs[mname], overall_base_ms)

    for gname, acc_map in group_accs.items():
        g_base_ms = float(np.mean(acc_map["full_1280_fp32"]["e2e_ms"]))
        summary_payload["groups"][gname] = {
            m["name"]: summarize_acc(acc_map[m["name"]], g_base_ms) for m in MODES
        }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2, ensure_ascii=False)

    print_table("OVERALL (All 6 Videos, 360 Frames)", summary_payload["overall"])
    for gname, rows in summary_payload["groups"].items():
        base_tot = rows["full_1280_fp32"]["base_total"]
        ctr_tot = rows["full_1280_fp32"]["base_center"]
        ctr_pct = (rows["full_1280_fp32"]["center_pct"] or 0.0) * 100.0
        print_table(f"GROUP: {gname} (Baseline Peds={base_tot}, Center40%={ctr_tot} [{ctr_pct:.1f}%])", rows)

    print(f"\nSaved benchmark report: {OUTPUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Benchmark hband ROI sweep and zero-dependency PyTorch FP16 + CUDA Graph acceleration for YOLO11n-pose."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from ultralytics import YOLO

THIS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(THIS_DIR))

from bench_roi_modes import (  # noqa: E402
    CONF_THRESH,
    IOU_MATCH_THRESH,
    RELIABLE_HEIGHT_PX,
    SAMPLE_FRAMES_PER_VIDEO,
    VIDEO_GROUPS,
    WARMUP_FRAMES,
    WEIGHT_PATH,
    accumulate_video_metrics,
    apply_ghost_gate,
    extract_raw,
    init_acc,
    load_evenly_sampled_frames,
    summarize_acc,
)

REPO_ROOT = THIS_DIR.parents[2]
OUTPUT_JSON = REPO_ROOT / "pocs" / "poc_01_stgcn" / "output" / "bench_hband_and_cudagraph.json"


def compute_letterbox_params(orig_w: int, orig_h: int, y_frac: Tuple[float, float], target_w: int = 1280) -> Dict[str, Any]:
    """Compute crop y-bounds and exact 32-aligned letterbox geometry for a horizontal band."""
    y0 = int(round(y_frac[0] * orig_h))
    y1 = int(round(y_frac[1] * orig_h))
    crop_h = y1 - y0
    scale = target_w / float(orig_w)
    new_h = int(round(crop_h * scale))
    h_in = int(math.ceil(new_h / 32.0) * 32)
    dh = (h_in - new_h) / 2.0
    pad_top = int(round(dh - 0.1))
    return {
        "y0": y0,
        "y1": y1,
        "crop_h": crop_h,
        "orig_w": orig_w,
        "orig_h": orig_h,
        "scale": scale,
        "new_h": new_h,
        "w_in": target_w,
        "h_in": h_in,
        "pad_top": pad_top,
    }


def preprocess_crop_gpu(
    frame: np.ndarray,
    geom: Dict[str, Any],
    static_in: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Crop horizontal band on CPU view, convert BGR->RGB + FP16 + bilinear resize + letterbox on GPU."""
    y0, y1 = geom["y0"], geom["y1"]
    crop = frame[y0:y1, :]
    if not crop.flags["C_CONTIGUOUS"]:
        crop = np.ascontiguousarray(crop)

    t_gpu = torch.from_numpy(crop).to("cuda", non_blocking=False)
    # BGR -> RGB, HWC -> NCHW, half / 255.0
    rgb = t_gpu.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.half).mul_(1.0 / 255.0)
    resized = F.interpolate(rgb, size=(geom["new_h"], geom["w_in"]), mode="bilinear", align_corners=False)

    if static_in is None:
        buf = torch.full(
            (1, 3, geom["h_in"], geom["w_in"]),
            114.0 / 255.0,
            device="cuda",
            dtype=torch.half,
        )
    else:
        buf = static_in
    pt = geom["pad_top"]
    buf[:, :, pt : pt + geom["new_h"], :].copy_(resized)
    return buf


def postprocess_pose_gpu(
    raw_out: torch.Tensor,
    geom: Dict[str, Any],
    conf_thresh: float = CONF_THRESH,
    iou_thresh: float = 0.70,
    max_det: int = 300,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Decode (1, 56, N) pose tensor on GPU with torchvision NMS, remap coords, and apply ghost gate."""
    pred = raw_out[0].transpose(0, 1)  # (N, 56)
    scores_all = pred[:, 4]
    keep = scores_all >= conf_thresh
    if not torch.any(keep):
        return (
            np.zeros((0, 4), dtype=np.float32),
            np.zeros((0,), dtype=np.float32),
            np.zeros((0, 17, 3), dtype=np.float32),
        )

    pred_k = pred[keep]
    scores_f = pred_k[:, 4].float()
    if pred_k.shape[0] > 1000:
        topk = torch.topk(scores_f, 1000)
        pred_k = pred_k[topk.indices]
        scores_f = topk.values

    cx, cy, bw, bh = pred_k[:, 0], pred_k[:, 1], pred_k[:, 2], pred_k[:, 3]
    half_w = 0.5 * bw
    half_h = 0.5 * bh
    boxes_in = torch.stack([cx - half_w, cy - half_h, cx + half_w, cy + half_h], dim=1).float()

    nms_idx = torchvision.ops.nms(boxes_in, scores_f, iou_threshold=iou_thresh)[:max_det]
    boxes_sel = boxes_in[nms_idx]
    scores_sel = scores_f[nms_idx]
    kps_sel = pred_k[nms_idx, 5:].view(-1, 17, 3).float()

    scale = geom["scale"]
    pad_top = float(geom["pad_top"])
    y0 = float(geom["y0"])
    y1 = float(geom["y1"])
    orig_w = float(geom["orig_w"])

    boxes_sel[:, 0] = (boxes_sel[:, 0] / scale).clamp_(0.0, orig_w)
    boxes_sel[:, 2] = (boxes_sel[:, 2] / scale).clamp_(0.0, orig_w)
    boxes_sel[:, 1] = ((boxes_sel[:, 1] - pad_top) / scale + y0).clamp_(y0, y1)
    boxes_sel[:, 3] = ((boxes_sel[:, 3] - pad_top) / scale + y0).clamp_(y0, y1)

    kps_sel[:, :, 0] = (kps_sel[:, :, 0] / scale).clamp_(0.0, orig_w)
    kps_sel[:, :, 1] = ((kps_sel[:, :, 1] - pad_top) / scale + y0).clamp_(y0, y1)

    boxes_np = boxes_sel.cpu().numpy().astype(np.float32)
    scores_np = scores_sel.cpu().numpy().astype(np.float32)
    kps_np = kps_sel.cpu().numpy().astype(np.float32)
    return apply_ghost_gate(boxes_np, scores_np, kps_np)


class DirectPoseRunner:
    """Direct PyTorch FP16 runner (optional CUDA Graph) bypassing Ultralytics wrapper."""

    def __init__(self, weight_path: Path, geom: Dict[str, Any], use_cudagraph: bool) -> None:
        self.geom = geom
        self.use_cudagraph = use_cudagraph
        yolo = YOLO(str(weight_path))
        self.model = yolo.model.fuse(verbose=False).cuda().eval().half()
        self.static_in = torch.full(
            (1, 3, geom["h_in"], geom["w_in"]),
            114.0 / 255.0,
            device="cuda",
            dtype=torch.half,
        )
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.static_out: Optional[torch.Tensor] = None
        if use_cudagraph:
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(5):
                    _ = self.model(self.static_in)
            torch.cuda.current_stream().wait_stream(s)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=s):
                out = self.model(self.static_in)
                self.static_out = out[0] if isinstance(out, (tuple, list)) else out
            torch.cuda.synchronize()

    def run_frames(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        for i in range(min(WARMUP_FRAMES, len(frames))):
            _ = self._infer_one(frames[i % len(frames)])
        torch.cuda.synchronize()

        e2e_ms: List[float] = []
        fwd_ms: List[float] = []
        detections: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        ev_start = torch.cuda.Event(enable_timing=True)
        ev_end = torch.cuda.Event(enable_timing=True)

        for fr in frames:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            preprocess_crop_gpu(fr, self.geom, self.static_in)
            ev_start.record()
            if self.use_cudagraph and self.graph is not None and self.static_out is not None:
                self.graph.replay()
                raw_out = self.static_out
            else:
                out = self.model(self.static_in)
                raw_out = out[0] if isinstance(out, (tuple, list)) else out
            ev_end.record()
            boxes, scores, kps = postprocess_pose_gpu(raw_out, self.geom)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            e2e_ms.append((t1 - t0) * 1000.0)
            fwd_ms.append(float(ev_start.elapsed_time(ev_end)))
            detections.append((boxes, scores, kps))

        return {
            "tensor_shape": [1, 3, self.geom["h_in"], self.geom["w_in"]],
            "e2e_ms": e2e_ms,
            "infer_ms": fwd_ms,
            "detections": detections,
            "seam_crossed": 0,
        }

    def _infer_one(self, fr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        preprocess_crop_gpu(fr, self.geom, self.static_in)
        if self.use_cudagraph and self.graph is not None and self.static_out is not None:
            self.graph.replay()
            raw_out = self.static_out
        else:
            out = self.model(self.static_in)
            raw_out = out[0] if isinstance(out, (tuple, list)) else out
        return postprocess_pose_gpu(raw_out, self.geom)


def run_ultralytics_hband(
    model: YOLO,
    frames: List[np.ndarray],
    geom: Dict[str, Any],
) -> Dict[str, Any]:
    y0, y1 = geom["y0"], geom["y1"]
    for i in range(min(WARMUP_FRAMES, len(frames))):
        fr = frames[i % len(frames)]
        crop = fr[y0:y1, :] if (y0 > 0 or y1 < fr.shape[0]) else fr
        if not crop.flags["C_CONTIGUOUS"]:
            crop = np.ascontiguousarray(crop)
        model(crop, verbose=False, device="cuda", imgsz=1280, conf=CONF_THRESH, classes=[0], half=False)
    torch.cuda.synchronize()

    e2e_ms: List[float] = []
    infer_ms: List[float] = []
    detections: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    for fr in frames:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        crop = fr[y0:y1, :] if (y0 > 0 or y1 < fr.shape[0]) else fr
        if not crop.flags["C_CONTIGUOUS"]:
            crop = np.ascontiguousarray(crop)
        res = model(crop, verbose=False, device="cuda", imgsz=1280, conf=CONF_THRESH, classes=[0], half=False)
        r0 = res[0]
        boxes, scores, kps = extract_raw(r0)
        if len(boxes) > 0 and y0 > 0:
            boxes[:, [1, 3]] += y0
            kps[:, :, 1] += y0
        boxes, scores, kps = apply_ghost_gate(boxes, scores, kps)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        e2e_ms.append((t1 - t0) * 1000.0)
        infer_ms.append(float(r0.speed.get("inference", 0.0)))
        detections.append((boxes, scores, kps))

    return {
        "tensor_shape": [1, 3, geom["h_in"], geom["w_in"]],
        "e2e_ms": e2e_ms,
        "infer_ms": infer_ms,
        "detections": detections,
        "seam_crossed": 0,
    }


MODE_SPECS: List[Dict[str, Any]] = [
    {"name": "full_1280_fp32", "kind": "ultra", "y_frac": (0.00, 1.00)},
    {"name": "hband_15_85_fp32", "kind": "ultra", "y_frac": (0.15, 0.85)},
    {"name": "hband_15_90_fp32", "kind": "ultra", "y_frac": (0.15, 0.90)},
    {"name": "hband_20_85_fp32", "kind": "ultra", "y_frac": (0.20, 0.85)},
    {"name": "hband_25_85_fp32", "kind": "ultra", "y_frac": (0.25, 0.85)},
    {"name": "direct_fp16_full", "kind": "direct", "y_frac": (0.00, 1.00), "cudagraph": False},
    {"name": "cudagraph_fp16_full", "kind": "direct", "y_frac": (0.00, 1.00), "cudagraph": True},
    {"name": "cudagraph_fp16_hb15_85", "kind": "direct", "y_frac": (0.15, 0.85), "cudagraph": True},
    {"name": "cudagraph_fp16_hb25_85", "kind": "direct", "y_frac": (0.25, 0.85), "cudagraph": True},
]


def print_table(title: str, rows: Dict[str, Dict[str, Any]]) -> None:
    print(f"\n=== {title} ===")
    header = (
        f"{'Mode':<24} {'Shape':<14} {'MP':>5} {'Mean':>7} {'p95':>7} {'Fwd':>7} {'Spd':>5} "
        f"{'RecAll':>7} {'Rec118':>7} {'KP_L2':>6} {'Extra':>6}"
    )
    print(header)
    print("-" * len(header))
    for name, s in rows.items():
        sh = "x".join(str(x) for x in s["tensor_shape"]) if s["tensor_shape"] else "-"
        ra = f"{s['recall_all']*100:6.1f}%" if s["recall_all"] is not None else "    N/A"
        rr = f"{s['recall_reliable']*100:6.1f}%" if s["recall_reliable"] is not None else "    N/A"
        kp = f"{s['kp_mean_l2_px']:6.2f}" if s["kp_mean_l2_px"] is not None else "   N/A"
        print(
            f"{name:<24} {sh:<14} {s['input_mp']:>5.2f} {s['mean_ms']:>6.2f}ms {s['p95_ms']:>6.2f}ms "
            f"{s['infer_ms']:>6.2f} {s['speedup_vs_fp32']:>4.2f}x {ra:>7} {rr:>7} {kp:>6} {s['extra_unmatched']:>6}"
        )


def main() -> int:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required.")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu_name} | PyTorch: {torch.__version__} | Weights: {WEIGHT_PATH.name}")

    ultra_models: Dict[str, YOLO] = {}
    direct_runners: Dict[Tuple[str, int, int], DirectPoseRunner] = {}

    group_accs = {g: {m["name"]: init_acc() for m in MODE_SPECS} for g in VIDEO_GROUPS}
    overall_accs = {m["name"]: init_acc() for m in MODE_SPECS}
    video_info: List[Dict[str, Any]] = []

    for gname, paths in VIDEO_GROUPS.items():
        for vp in paths:
            frames, w, h = load_evenly_sampled_frames(vp, SAMPLE_FRAMES_PER_VIDEO)
            print(f"[{gname}] {vp.name}: {len(frames)} frames ({w}x{h})")
            if not frames:
                raise RuntimeError(f"No frames decoded from {vp}")

            mode_outputs: Dict[str, Dict[str, Any]] = {}
            with torch.no_grad():
                for spec in MODE_SPECS:
                    mname = spec["name"]
                    geom = compute_letterbox_params(w, h, spec["y_frac"], target_w=1280)
                    if spec["kind"] == "ultra":
                        if mname not in ultra_models:
                            ultra_models[mname] = YOLO(str(WEIGHT_PATH))
                        mode_outputs[mname] = run_ultralytics_hband(ultra_models[mname], frames, geom)
                    else:
                        key = (mname, w, h)
                        if key not in direct_runners:
                            direct_runners[key] = DirectPoseRunner(
                                WEIGHT_PATH,
                                geom,
                                use_cudagraph=bool(spec["cudagraph"]),
                            )
                        mode_outputs[mname] = direct_runners[key].run_frames(frames)

            base_dets = mode_outputs["full_1280_fp32"]["detections"]
            base_count = sum(len(b) for b, _, _ in base_dets)
            if base_count == 0:
                raise RuntimeError(f"Zero baseline detections on {vp.name}")
            video_info.append(
                {
                    "group": gname,
                    "video": vp.name,
                    "frames": len(frames),
                    "resolution": f"{w}x{h}",
                    "baseline_ped_dets": int(base_count),
                }
            )

            for spec in MODE_SPECS:
                mname = spec["name"]
                accumulate_video_metrics(group_accs[gname][mname], base_dets, mode_outputs[mname], w)
                accumulate_video_metrics(overall_accs[mname], base_dets, mode_outputs[mname], w)

    payload: Dict[str, Any] = {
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
    for spec in MODE_SPECS:
        mname = spec["name"]
        payload["overall"][mname] = summarize_acc(overall_accs[mname], overall_base_ms)

    for gname, acc_map in group_accs.items():
        g_base_ms = float(np.mean(acc_map["full_1280_fp32"]["e2e_ms"]))
        payload["groups"][gname] = {
            spec["name"]: summarize_acc(acc_map[spec["name"]], g_base_ms) for spec in MODE_SPECS
        }

    OUTPUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, ensure_ascii=False)

    print_table("OVERALL (All 6 Videos, 357 Frames)", payload["overall"])
    for gname, rows in payload["groups"].items():
        base_tot = rows["full_1280_fp32"]["base_total"]
        print_table(f"GROUP: {gname} (Baseline Peds={base_tot})", rows)

    print(f"\nSaved benchmark report: {OUTPUT_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

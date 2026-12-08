"""Module 1: Perception & Quality Gates (YOLO11n-pose CUDA Graph FP16 + cached YOLO11n obstacles)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from pocs.common.contracts import ObjDetection, PedDetection

REPO_ROOT = Path(__file__).resolve().parents[3]
VEH_CLASS_IDS: Dict[int, str] = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

PoseInferFn = Callable[[np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray]]
ObjInferFn = Callable[[np.ndarray], List[Tuple[np.ndarray, float, int]]]


@dataclass
class DetectorConfig:
    """Configuration for Module 1 pedestrian pose & vehicle/obstacle detector."""

    pose_weights: Path = REPO_ROOT / "weights" / "yolo11n-pose.pt"
    obj_weights: Path = REPO_ROOT / "weights" / "yolo11n.pt"
    pose_backend: str = "auto"  # "auto" | "cudagraph_fp16" | "direct_fp16" | "ultralytics"
    pose_imgsz: int = 1280
    obj_imgsz: int = 640
    pose_conf: float = 0.15
    pose_nms_iou: float = 0.70
    obj_conf: float = 0.35
    obj_every_n_frames: int = 2
    ghost_kp_conf_thresh: float = 0.30
    ghost_min_spread_px: float = 5.0
    reliable_height_px: float = 118.0
    y_band: Optional[Tuple[float, float]] = None
    device: Optional[str] = None


def apply_ghost_skeleton_gate(
    boxes: np.ndarray,
    scores: np.ndarray,
    kps: np.ndarray,
    kp_conf_thresh: float = 0.30,
    min_spread_px: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Drop degenerate ghost skeletons with low keypoint confidence or collapsed span."""
    if len(boxes) == 0:
        return boxes, scores, kps
    vis = kps[:, :, 2].mean(axis=1)
    spread_x = kps[:, :, 0].max(axis=1) - kps[:, :, 0].min(axis=1)
    spread_y = kps[:, :, 1].max(axis=1) - kps[:, :, 1].min(axis=1)
    good = (vis >= kp_conf_thresh) & (spread_x > min_spread_px) & (spread_y > min_spread_px)
    return boxes[good], scores[good], kps[good]


def is_ego_hood_artifact(bbox_xyxy: np.ndarray, img_w: int, img_h: int) -> bool:
    """Return True if a vehicle detection box falls inside the bottom-center ego hood region."""
    x1, y1, x2, y2 = float(bbox_xyxy[0]), float(bbox_xyxy[1]), float(bbox_xyxy[2]), float(bbox_xyxy[3])
    cx = 0.5 * (x1 + x2)
    cy = 0.5 * (y1 + y2)
    return (cy > 0.78 * img_h) and (0.25 * img_w < cx < 0.75 * img_w)


def compute_letterbox_params(
    orig_w: int,
    orig_h: int,
    y_band: Optional[Tuple[float, float]] = None,
    target_w: int = 1280,
) -> Dict[str, Any]:
    """Compute crop y-bounds and stride-32 aligned letterbox geometry."""
    if y_band is None:
        y0, y1 = 0, int(orig_h)
    else:
        y0 = max(0, int(round(y_band[0] * orig_h)))
        y1 = min(int(orig_h), int(round(y_band[1] * orig_h)))
        if y1 <= y0:
            raise ValueError(f"Invalid y_band {y_band} for height {orig_h}")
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
        "orig_w": int(orig_w),
        "orig_h": int(orig_h),
        "scale": scale,
        "new_h": new_h,
        "w_in": int(target_w),
        "h_in": h_in,
        "pad_top": pad_top,
    }


def build_ped_detections(
    boxes: np.ndarray,
    scores: np.ndarray,
    kps_px: np.ndarray,
    img_w: int,
    img_h: int,
    reliable_height_px: float = 118.0,
) -> List[PedDetection]:
    """Convert raw post-gated pose arrays into PedDetection contracts."""
    if len(boxes) == 0:
        return []
    w_safe = max(float(img_w), 1.0)
    h_safe = max(float(img_h), 1.0)
    dets: List[PedDetection] = []
    for idx in range(len(boxes)):
        box = np.asarray(boxes[idx], dtype=np.float32)
        kp_px = np.asarray(kps_px[idx], dtype=np.float32)
        kp_norm = kp_px.copy()
        kp_norm[:, 0] /= w_safe
        kp_norm[:, 1] /= h_safe
        box_h = float(box[3] - box[1])
        dets.append(
            PedDetection(
                det_id=idx,
                bbox_px=box,
                score=float(scores[idx]),
                kps_px=kp_px,
                kps_norm=kp_norm,
                is_reliable_size=box_h >= reliable_height_px,
            )
        )
    return dets


def filter_obj_detections(
    raw_objs: List[Tuple[np.ndarray, float, int]],
    img_w: int,
    img_h: int,
    stale: bool = False,
) -> List[ObjDetection]:
    """Filter vehicle classes & ego-hood artifacts into ObjDetection contracts."""
    dets: List[ObjDetection] = []
    for raw_box, score, cls_id in raw_objs:
        cls_name = VEH_CLASS_IDS.get(int(cls_id))
        if cls_name is None:
            continue
        box = np.asarray(raw_box, dtype=np.float32)
        if is_ego_hood_artifact(box, img_w, img_h):
            continue
        dets.append(
            ObjDetection(
                det_id=len(dets),
                cls_name=cls_name,
                bbox_px=box,
                score=float(score),
                stale=stale,
            )
        )
    return dets


class _DirectPoseEngine:
    """Direct PyTorch FP16 + optional CUDA Graph YOLO11-pose inference engine."""

    def __init__(self, cfg: DetectorConfig, use_cudagraph: bool) -> None:
        import torch
        import torch.nn.functional as F
        import torchvision
        from ultralytics import YOLO

        self._torch = torch
        self._F = F
        self._tv_ops = torchvision.ops
        self.cfg = cfg
        self.use_cudagraph = use_cudagraph

        yolo = YOLO(str(cfg.pose_weights))
        self.model = yolo.model.fuse(verbose=False).cuda().eval().half()
        self._shape_key: Optional[Tuple[int, int]] = None
        self._geom: Optional[Dict[str, Any]] = None
        self._static_in: Optional[Any] = None
        self._graph: Optional[Any] = None
        self._static_out: Optional[Any] = None

    def _prepare_shape(self, orig_w: int, orig_h: int) -> None:
        torch = self._torch
        geom = compute_letterbox_params(orig_w, orig_h, self.cfg.y_band, target_w=self.cfg.pose_imgsz)
        static_in = torch.full(
            (1, 3, geom["h_in"], geom["w_in"]),
            114.0 / 255.0,
            device="cuda",
            dtype=torch.half,
        )
        graph = None
        static_out = None
        if self.use_cudagraph:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                with torch.no_grad():
                    for _ in range(3):
                        _ = self.model(static_in)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                with torch.no_grad():
                    out = self.model(static_in)
                    static_out = out[0] if isinstance(out, (tuple, list)) else out
            torch.cuda.synchronize()

        self._shape_key = (orig_h, orig_w)
        self._geom = geom
        self._static_in = static_in
        self._graph = graph
        self._static_out = static_out

    def __call__(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        torch = self._torch
        h, w = frame_bgr.shape[:2]
        if self._shape_key != (h, w):
            self._prepare_shape(w, h)

        geom = self._geom
        static_in = self._static_in
        assert geom is not None and static_in is not None

        crop = frame_bgr[geom["y0"] : geom["y1"], :]
        if not crop.flags["C_CONTIGUOUS"]:
            crop = np.ascontiguousarray(crop)

        with torch.no_grad():
            t_gpu = torch.from_numpy(crop).to("cuda", non_blocking=False)
            rgb = t_gpu.flip(-1).permute(2, 0, 1).unsqueeze(0).to(dtype=torch.half).mul_(1.0 / 255.0)
            resized = self._F.interpolate(rgb, size=(geom["new_h"], geom["w_in"]), mode="bilinear", align_corners=False)
            pt = geom["pad_top"]
            static_in[:, :, pt : pt + geom["new_h"], :].copy_(resized)

            if self.use_cudagraph and self._graph is not None and self._static_out is not None:
                self._graph.replay()
                raw_out = self._static_out
            else:
                out = self.model(static_in)
                raw_out = out[0] if isinstance(out, (tuple, list)) else out

            pred = raw_out[0].transpose(0, 1)
            keep = pred[:, 4] >= self.cfg.pose_conf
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
            boxes_in = torch.stack([cx - 0.5 * bw, cy - 0.5 * bh, cx + 0.5 * bw, cy + 0.5 * bh], dim=1).float()
            nms_idx = self._tv_ops.nms(boxes_in, scores_f, iou_threshold=self.cfg.pose_nms_iou)[:300]

            boxes_sel = boxes_in[nms_idx]
            scores_sel = scores_f[nms_idx]
            kps_sel = pred_k[nms_idx, 5:].view(-1, 17, 3).float()

            scale = float(geom["scale"])
            pad_top = float(geom["pad_top"])
            y0 = float(geom["y0"])
            y1 = float(geom["y1"])
            orig_w = float(geom["orig_w"])

            boxes_sel[:, [0, 2]] = (boxes_sel[:, [0, 2]] / scale).clamp_(0.0, orig_w)
            boxes_sel[:, [1, 3]] = ((boxes_sel[:, [1, 3]] - pad_top) / scale + y0).clamp_(y0, y1)
            kps_sel[:, :, 0] = (kps_sel[:, :, 0] / scale).clamp_(0.0, orig_w)
            kps_sel[:, :, 1] = ((kps_sel[:, :, 1] - pad_top) / scale + y0).clamp_(y0, y1)

            return (
                boxes_sel.cpu().numpy().astype(np.float32),
                scores_sel.cpu().numpy().astype(np.float32),
                kps_sel.cpu().numpy().astype(np.float32),
            )


class _UltralyticsPoseEngine:
    """Fallback Ultralytics wrapper pose inference (CPU or non-CUDA-Graph GPU)."""

    def __init__(self, cfg: DetectorConfig, device: str) -> None:
        from ultralytics import YOLO

        self.cfg = cfg
        self.device = device
        self.model = YOLO(str(cfg.pose_weights))

    def __call__(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        h = frame_bgr.shape[0]
        y0 = 0 if self.cfg.y_band is None else max(0, int(round(self.cfg.y_band[0] * h)))
        y1 = h if self.cfg.y_band is None else min(h, int(round(self.cfg.y_band[1] * h)))
        crop = frame_bgr[y0:y1, :] if (y0 > 0 or y1 < h) else frame_bgr
        if not crop.flags["C_CONTIGUOUS"]:
            crop = np.ascontiguousarray(crop)

        r0 = self.model(
            crop,
            verbose=False,
            device=self.device,
            imgsz=self.cfg.pose_imgsz,
            conf=self.cfg.pose_conf,
            iou=self.cfg.pose_nms_iou,
            classes=[0],
        )[0]
        if r0.boxes is None or len(r0.boxes) == 0 or r0.keypoints is None:
            return (
                np.zeros((0, 4), dtype=np.float32),
                np.zeros((0,), dtype=np.float32),
                np.zeros((0, 17, 3), dtype=np.float32),
            )
        boxes = r0.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = r0.boxes.conf.cpu().numpy().astype(np.float32)
        kps = r0.keypoints.data.cpu().numpy().astype(np.float32)
        if y0 > 0:
            boxes[:, [1, 3]] += y0
            kps[:, :, 1] += y0
        return boxes, scores, kps


class _UltralyticsObjEngine:
    """Ultralytics YOLO11n vehicle/obstacle inference engine."""

    def __init__(self, cfg: DetectorConfig, device: str) -> None:
        from ultralytics import YOLO

        self.cfg = cfg
        self.device = device
        self.model = YOLO(str(cfg.obj_weights))

    def __call__(self, frame_bgr: np.ndarray) -> List[Tuple[np.ndarray, float, int]]:
        r0 = self.model(
            frame_bgr,
            verbose=False,
            device=self.device,
            imgsz=self.cfg.obj_imgsz,
            conf=self.cfg.obj_conf,
        )[0]
        if r0.boxes is None or len(r0.boxes) == 0:
            return []
        boxes = r0.boxes.xyxy.cpu().numpy().astype(np.float32)
        scores = r0.boxes.conf.cpu().numpy().astype(np.float32)
        cls_ids = r0.boxes.cls.cpu().numpy().astype(int)
        return [(boxes[i], float(scores[i]), int(cls_ids[i])) for i in range(len(boxes))]


class PerceptionDetector:
    """Module 1 detector integrating pose quality gates, size gate, and cached half-rate vehicles."""

    def __init__(
        self,
        config: Optional[DetectorConfig] = None,
        pose_fn: Optional[PoseInferFn] = None,
        obj_fn: Optional[ObjInferFn] = None,
    ) -> None:
        self.cfg = config or DetectorConfig()
        self._pose_fn = pose_fn
        self._obj_fn = obj_fn
        self._cached_objs: Optional[List[ObjDetection]] = None

    def _resolve_device_and_backend(self) -> Tuple[str, str]:
        import torch

        dev = self.cfg.device
        if dev is None:
            dev = "cuda" if torch.cuda.is_available() else "cpu"
        backend = self.cfg.pose_backend
        if backend == "auto":
            backend = "cudagraph_fp16" if dev.startswith("cuda") else "ultralytics"
        if backend in ("cudagraph_fp16", "direct_fp16") and not dev.startswith("cuda"):
            backend = "ultralytics"
        return dev, backend

    def _ensure_models(self) -> None:
        if self._pose_fn is not None and self._obj_fn is not None:
            return
        dev, backend = self._resolve_device_and_backend()
        if self._pose_fn is None:
            if backend == "cudagraph_fp16":
                self._pose_fn = _DirectPoseEngine(self.cfg, use_cudagraph=True)
            elif backend == "direct_fp16":
                self._pose_fn = _DirectPoseEngine(self.cfg, use_cudagraph=False)
            elif backend == "ultralytics":
                self._pose_fn = _UltralyticsPoseEngine(self.cfg, device=dev)
            else:
                raise ValueError(f"Unsupported pose_backend: {backend}")
        if self._obj_fn is None:
            self._obj_fn = _UltralyticsObjEngine(self.cfg, device=dev)

    def warmup(self, frame_bgr: np.ndarray) -> None:
        """Eagerly load models and run one pass (capturing CUDA Graph if enabled)."""
        self._ensure_models()
        assert self._pose_fn is not None and self._obj_fn is not None
        _ = self._pose_fn(frame_bgr)
        _ = self._obj_fn(frame_bgr)

    def reset(self) -> None:
        """Clear cached vehicle detections across stream/scenario resets."""
        self._cached_objs = None

    def detect(
        self,
        frame_bgr: np.ndarray,
        frame_idx: int,
    ) -> Tuple[List[PedDetection], List[ObjDetection], Dict[str, float]]:
        """Run Module 1 perception and return (det_pose, det_obj, timings_ms)."""
        self._ensure_models()
        assert self._pose_fn is not None and self._obj_fn is not None

        img_h, img_w = frame_bgr.shape[:2]

        t0 = time.perf_counter()
        boxes_raw, scores_raw, kps_raw = self._pose_fn(frame_bgr)
        boxes, scores, kps = apply_ghost_skeleton_gate(
            boxes_raw,
            scores_raw,
            kps_raw,
            kp_conf_thresh=self.cfg.ghost_kp_conf_thresh,
            min_spread_px=self.cfg.ghost_min_spread_px,
        )
        det_pose = build_ped_detections(
            boxes,
            scores,
            kps,
            img_w=img_w,
            img_h=img_h,
            reliable_height_px=self.cfg.reliable_height_px,
        )
        t1 = time.perf_counter()

        every_n = max(1, int(self.cfg.obj_every_n_frames))
        should_refresh_obj = (self._cached_objs is None) or (frame_idx % every_n == 0)
        if should_refresh_obj:
            raw_objs = self._obj_fn(frame_bgr)
            fresh_objs = filter_obj_detections(raw_objs, img_w=img_w, img_h=img_h, stale=False)
            self._cached_objs = fresh_objs
            det_obj = [
                ObjDetection(
                    det_id=o.det_id,
                    cls_name=o.cls_name,
                    bbox_px=o.bbox_px.copy(),
                    score=o.score,
                    stale=False,
                    sim_gt_id=o.sim_gt_id,
                )
                for o in fresh_objs
            ]
        else:
            det_obj = [
                ObjDetection(
                    det_id=o.det_id,
                    cls_name=o.cls_name,
                    bbox_px=o.bbox_px.copy(),
                    score=o.score,
                    stale=True,
                    sim_gt_id=o.sim_gt_id,
                )
                for o in (self._cached_objs or [])
            ]
        t2 = time.perf_counter()

        timings = {
            "det_pose_ms": (t1 - t0) * 1000.0,
            "det_obj_ms": (t2 - t1) * 1000.0,
            "det_total_ms": (t2 - t0) * 1000.0,
        }
        return det_pose, det_obj, timings

"""Pinhole Inverse Perspective Mapping (IPM) and class-size-prior defensive fusion."""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np

from pocs.common.contracts import CameraCalibration

# (width_m, length_m, height_m) physical priors aligned with docs/01 & docs/03
CLASS_SIZE_PRIORS: Dict[str, Tuple[float, float, float]] = {
    "person": (0.50, 0.45, 1.70),
    "car": (1.85, 4.50, 1.50),
    "truck": (2.40, 7.00, 3.00),
    "bus": (2.50, 10.50, 3.20),
    "motorcycle": (0.80, 2.10, 1.20),
    "bicycle": (0.65, 1.80, 1.10),
    "utility_box": (1.00, 0.80, 1.40),
}


class PinholeIPM:
    """Flat-ground pinhole IPM between pixel coordinates and BEV vehicle frame (X right, Y forward)."""

    def __init__(self, calib: CameraCalibration) -> None:
        self.calib = calib
        s = math.sin(calib.pitch_rad)
        c = math.cos(calib.pitch_rad)
        # Vehicle (+X right, +Y forward, +Z up) -> Camera (+x right, +y down, +z forward)
        self.R_veh_to_cam = np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, -s, -c],
                [0.0, c, -s],
            ],
            dtype=np.float64,
        )
        self.R_cam_to_veh = self.R_veh_to_cam.T
        self.cam_origin_veh = np.array(
            [0.0, calib.y_cam_offset, calib.height_m],
            dtype=np.float64,
        )

    def ground_zc_for_y(self, y_bev: float) -> float:
        """Camera-frame depth z_c for a ground point (Z=0) at longitudinal distance y_bev."""
        return (
            math.cos(self.calib.pitch_rad) * (float(y_bev) - self.calib.y_cam_offset)
            + math.sin(self.calib.pitch_rad) * self.calib.height_m
        )

    def x_from_pixel_at_y(self, u: float, y_bev: float) -> float:
        """Recover lateral X coordinate at a given ground Y from horizontal pixel u."""
        z_c = self.ground_zc_for_y(y_bev)
        return ((float(u) - self.calib.cx) / self.calib.fx) * z_c

    def project_3d_to_pixel(self, xyz_veh: np.ndarray) -> Optional[Tuple[float, float]]:
        """Project a single 3D point in vehicle BEV frame to pixel (u, v)."""
        pt = np.asarray(xyz_veh, dtype=np.float64).reshape(3)
        p_cam = self.R_veh_to_cam @ (pt - self.cam_origin_veh)
        if p_cam[2] <= 0.1:
            return None
        u = self.calib.fx * (p_cam[0] / p_cam[2]) + self.calib.cx
        v = self.calib.fy * (p_cam[1] / p_cam[2]) + self.calib.cy
        return (float(u), float(v))

    def project_points_3d_to_pixel(self, pts_veh: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Batch project (N, 3) points in vehicle BEV frame to pixels and validity mask."""
        pts = np.asarray(pts_veh, dtype=np.float64).reshape(-1, 3)
        rel = pts - self.cam_origin_veh[None, :]
        p_cam = rel @ self.R_veh_to_cam.T
        valid = p_cam[:, 2] > 0.1
        uv = np.full((len(pts), 2), np.nan, dtype=np.float64)
        if np.any(valid):
            z = p_cam[valid, 2]
            uv[valid, 0] = self.calib.fx * (p_cam[valid, 0] / z) + self.calib.cx
            uv[valid, 1] = self.calib.fy * (p_cam[valid, 1] / z) + self.calib.cy
        return uv, valid

    def pixel_to_bev(self, u: float, v: float) -> Optional[Tuple[float, float]]:
        """Intersect pixel ray with ground plane Z=0 to obtain BEV (X, Y) in meters."""
        r_cam = np.array(
            [
                (float(u) - self.calib.cx) / self.calib.fx,
                (float(v) - self.calib.cy) / self.calib.fy,
                1.0,
            ],
            dtype=np.float64,
        )
        r_veh = self.R_cam_to_veh @ r_cam
        if r_veh[2] >= -1e-6:
            return None
        scale = -self.calib.height_m / r_veh[2]
        x_bev = scale * r_veh[0]
        y_bev = self.calib.y_cam_offset + scale * r_veh[1]
        if y_bev <= 0.05 or y_bev > 120.0:
            return None
        return (float(x_bev), float(y_bev))

    @staticmethod
    def pedestrian_contact_pixel(
        bbox_px: np.ndarray,
        kps_px: Optional[np.ndarray],
        kp_conf_thresh: float = 0.30,
    ) -> Tuple[float, float]:
        """Extract ground contact pixel from ankles (15, 16) or fall back to bbox bottom-center."""
        if kps_px is not None and len(kps_px) >= 17:
            l_ankle = kps_px[15]
            r_ankle = kps_px[16]
            if float(l_ankle[2]) >= kp_conf_thresh and float(r_ankle[2]) >= kp_conf_thresh:
                return (
                    float(0.5 * (l_ankle[0] + r_ankle[0])),
                    float(0.5 * (l_ankle[1] + r_ankle[1])),
                )
        x1, _, x2, y2 = map(float, bbox_px)
        return (0.5 * (x1 + x2), y2)

    def size_prior_distance(self, bbox_px: np.ndarray, cls_name: str) -> Optional[float]:
        """Estimate longitudinal distance Y_prior from horizontal bbox width and class priors."""
        x1, _, x2, _ = map(float, bbox_px)
        n1 = (x1 - self.calib.cx) / self.calib.fx
        n2 = (x2 - self.calib.cx) / self.calib.fx
        dn = n2 - n1
        if dn <= 1e-5:
            return None

        width_m, length_m, _ = CLASS_SIZE_PRIORS.get(cls_name, (1.85, 4.50, 1.50))
        if cls_name == "person":
            y_prior = width_m / dn
        elif n1 > 0.0:
            y_prior = (width_m + n1 * length_m) / dn
        elif n2 < 0.0:
            y_prior = (width_m + abs(n2) * length_m) / dn
        else:
            y_prior = width_m / dn

        if y_prior <= 0.05 or y_prior > 120.0:
            return None
        return float(y_prior)

    def estimate_bev_with_prior(
        self,
        contact_uv: Tuple[float, float],
        bbox_px: np.ndarray,
        cls_name: str,
        diff_thresh: float = 0.20,
    ) -> Tuple[Optional[Tuple[float, float]], bool]:
        """Fuse ground IPM with class-size prior; defensively select nearer distance on >20% mismatch."""
        bev_ipm = self.pixel_to_bev(contact_uv[0], contact_uv[1])
        y_prior = self.size_prior_distance(bbox_px, cls_name)

        if bev_ipm is None:
            if y_prior is None:
                return None, False
            u_center = 0.5 * (float(bbox_px[0]) + float(bbox_px[2]))
            x_est = self.x_from_pixel_at_y(u_center, y_prior)
            return (float(x_est), float(y_prior)), True

        x_ipm, y_ipm = bev_ipm
        if y_prior is not None:
            rel_diff = abs(y_ipm - y_prior) / max(y_prior, 1e-6)
            if rel_diff > diff_thresh:
                y_fused = min(y_ipm, y_prior)
                x_fused = x_ipm * (y_fused / max(y_ipm, 1e-6))
                return (float(x_fused), float(y_fused)), True

        return (float(x_ipm), float(y_ipm)), False

    @staticmethod
    def compensate_ego_motion(
        pos_prev_bev: Tuple[float, float],
        v_ego: Optional[float],
        dt: float,
    ) -> Tuple[float, float]:
        """Predict previous BEV coordinate in current ego frame after dt seconds."""
        if v_ego is None:
            return (float(pos_prev_bev[0]), float(pos_prev_bev[1]))
        return (float(pos_prev_bev[0]), float(pos_prev_bev[1]) - float(v_ego) * float(dt))

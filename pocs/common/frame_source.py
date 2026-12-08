"""Unified FrameSource abstractions for Sim3D, recorded video, and Android live feeds."""

from __future__ import annotations

from abc import ABC, abstractmethod
import csv
import json
import math
from pathlib import Path
import socket
from typing import Any, Dict, Optional, Union

import cv2

from pocs.common.contracts import CameraCalibration, RawFramePacket


class FrameSource(ABC):
    """Abstract video/telemetry frame source consumed by downstream risk pipelines."""

    @abstractmethod
    def read(self) -> Optional[RawFramePacket]:
        """Return the next RawFramePacket or None if stream ended."""

    @abstractmethod
    def reset(self) -> None:
        """Reset stream back to initial state if supported."""

    @abstractmethod
    def close(self) -> None:
        """Release underlying capture resources."""

    def __enter__(self) -> "FrameSource":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()


class RecordedVideoSource(FrameSource):
    """FrameSource reading recorded MP4/WEBM video + optional telemetry CSV & GT JSON."""

    def __init__(
        self,
        video_path: Union[str, Path],
        camera_calib: Optional[CameraCalibration] = None,
        telemetry_csv: Optional[Union[str, Path]] = None,
        gt_json: Optional[Union[str, Path]] = None,
        default_v_ego: Optional[float] = None,
    ) -> None:
        self.video_path = str(video_path)
        self.camera_calib = camera_calib
        self.default_v_ego = default_v_ego
        self._cap = cv2.VideoCapture(self.video_path)
        self._fps = float(self._cap.get(cv2.CAP_PROP_FPS) or 30.0)
        if self._fps <= 1e-3:
            self._fps = 30.0
        self._frame_idx = 0
        self._telemetry = self._load_telemetry(telemetry_csv) if telemetry_csv else {}
        self._gt_by_frame = self._load_gt(gt_json) if gt_json else {}

    @staticmethod
    def _load_telemetry(path: Union[str, Path]) -> Dict[int, Dict[str, float]]:
        table: Dict[int, Dict[str, float]] = {}
        with open(path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for idx, row in enumerate(reader):
                frame_id = int(row["frame_idx"]) if "frame_idx" in row and row["frame_idx"] != "" else idx
                entry: Dict[str, float] = {}
                if row.get("v_ego", "") != "":
                    entry["v_ego"] = float(row["v_ego"])
                if row.get("pitch_delta_deg", "") != "":
                    entry["pitch_delta_rad"] = math.radians(float(row["pitch_delta_deg"]))
                table[frame_id] = entry
        return table

    @staticmethod
    def _load_gt(path: Union[str, Path]) -> Dict[int, Any]:
        with open(path, "r", encoding="utf-8") as f:
            raw = json.load(f)
        if isinstance(raw, dict) and "frames" in raw:
            return {int(item["frame_idx"]): item for item in raw["frames"]}
        if isinstance(raw, list):
            return {int(item.get("frame_idx", i)): item for i, item in enumerate(raw)}
        return {}

    def read(self) -> Optional[RawFramePacket]:
        if not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        idx = self._frame_idx
        self._frame_idx += 1
        pos_msec = float(self._cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
        frame_ts = pos_msec * 1e-3 if pos_msec > 0.0 else idx / self._fps

        telem = self._telemetry.get(idx, {})
        v_ego = telem.get("v_ego", self.default_v_ego)
        pitch_delta = telem.get("pitch_delta_rad", 0.0)

        return RawFramePacket(
            frame_idx=idx,
            frame_ts=frame_ts,
            frame_bgr=frame,
            v_ego=v_ego,
            camera_calib=self.camera_calib,
            pitch_delta_rad=pitch_delta,
        )

    def reset(self) -> None:
        self._frame_idx = 0
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    def close(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()


class AndroidPhoneSource(FrameSource):
    """FrameSource for Android USB UVC webcam, ADB/Wi-Fi RTSP/MJPEG, and UDP telemetry.

    Supports:
      - Android 14+ USB Webcam mode or DroidCam/Iriun virtual camera via ``camera_index``.
      - ``adb forward`` or LAN RTSP/MJPEG URL via ``stream_url``.
      - Optional non-blocking UDP JSON telemetry listener (``{"v_ego": m/s, "pitch_deg": deg}``).
    """

    def __init__(
        self,
        camera_index: Optional[int] = None,
        stream_url: Optional[str] = None,
        camera_calib: Optional[CameraCalibration] = None,
        telemetry_udp_port: Optional[int] = None,
        default_v_ego: Optional[float] = None,
        fps_fallback: float = 30.0,
    ) -> None:
        if camera_index is None and stream_url is None:
            raise ValueError("Specify either camera_index or stream_url for AndroidPhoneSource.")
        self.camera_index = camera_index
        self.stream_url = stream_url
        self.camera_calib = camera_calib
        self.default_v_ego = default_v_ego
        self.fps_fallback = fps_fallback
        self._frame_idx = 0
        self._start_wall: Optional[float] = None

        target: Union[int, str] = stream_url if stream_url is not None else int(camera_index)
        self._cap = cv2.VideoCapture(target)
        if self._cap.isOpened():
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._latest_v_ego: Optional[float] = default_v_ego
        self._latest_pitch_delta_rad: float = 0.0
        self._sock: Optional[socket.socket] = None
        if telemetry_udp_port is not None:
            self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            self._sock.bind(("0.0.0.0", int(telemetry_udp_port)))
            self._sock.setblocking(False)

    def _poll_udp_telemetry(self) -> None:
        if self._sock is None:
            return
        while True:
            try:
                data, _ = self._sock.recvfrom(4096)
            except BlockingIOError:
                break
            except OSError:
                break
            try:
                payload = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
            if not isinstance(payload, dict):
                continue
            if "v_ego" in payload and payload["v_ego"] is not None:
                try:
                    self._latest_v_ego = float(payload["v_ego"])
                except (TypeError, ValueError):
                    pass
            if "pitch_deg" in payload and payload["pitch_deg"] is not None:
                try:
                    self._latest_pitch_delta_rad = math.radians(float(payload["pitch_deg"]))
                except (TypeError, ValueError):
                    pass

    def read(self) -> Optional[RawFramePacket]:
        if not self._cap.isOpened():
            return None
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return None

        self._poll_udp_telemetry()
        idx = self._frame_idx
        self._frame_idx += 1
        frame_ts = idx / self.fps_fallback

        return RawFramePacket(
            frame_idx=idx,
            frame_ts=frame_ts,
            frame_bgr=frame,
            v_ego=self._latest_v_ego,
            camera_calib=self.camera_calib,
            pitch_delta_rad=self._latest_pitch_delta_rad,
        )

    def reset(self) -> None:
        self._frame_idx = 0

    def close(self) -> None:
        if self._cap is not None and self._cap.isOpened():
            self._cap.release()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

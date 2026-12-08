"""Shared data contracts and FrameSource abstractions across PoC sandboxes."""

from pocs.common.contracts import (
    CameraCalibration,
    FrameContext,
    LatentPedestrian,
    ObjDetection,
    ObjectRisk,
    ObstacleTrack,
    PedDetection,
    PedestrianTrackState,
    RawFramePacket,
    RiskSummary,
    ShadowPolygon,
    SimGroundTruth,
    WorldState,
    WorldStateRow,
)
from pocs.common.frame_source import AndroidPhoneSource, FrameSource, RecordedVideoSource

__all__ = [
    "AndroidPhoneSource",
    "CameraCalibration",
    "FrameContext",
    "FrameSource",
    "LatentPedestrian",
    "ObjDetection",
    "ObjectRisk",
    "ObstacleTrack",
    "PedDetection",
    "PedestrianTrackState",
    "RawFramePacket",
    "RecordedVideoSource",
    "RiskSummary",
    "ShadowPolygon",
    "SimGroundTruth",
    "WorldState",
    "WorldStateRow",
]

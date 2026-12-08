"""Pure-Python lightweight 3D simulator PoC for geometry, occlusion, and risk testing."""

from pocs.poc_00_sim3d.pipeline_sim import MetricsCollector, SimRiskPipeline
from pocs.poc_00_sim3d.scenarios import SCENARIO_NAMES, Sim3DSource, build_scenario
from pocs.poc_00_sim3d.scene import SimObstacle, SimPedestrian, SimWorld

__all__ = [
    "MetricsCollector",
    "SCENARIO_NAMES",
    "Sim3DSource",
    "SimObstacle",
    "SimPedestrian",
    "SimRiskPipeline",
    "SimWorld",
    "build_scenario",
]

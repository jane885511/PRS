"""Interactive drivable 3D city & multi-pedestrian simulator PoC."""

from pocs.poc_00_city_drive.city_renderer import render_city_frame, render_city_hud
from pocs.poc_00_city_drive.city_source import City3DSource
from pocs.poc_00_city_drive.city_world import (
    CityBuilding,
    CityObstacle,
    CityPedestrian,
    CityWorld,
    EgoVehicle,
    world_to_ego,
    world_vec_to_ego,
)


def __getattr__(name: str):
    if name == "CityDriveController":
        from pocs.poc_00_city_drive.run_city import CityDriveController

        return CityDriveController
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CityBuilding",
    "CityObstacle",
    "CityPedestrian",
    "CityWorld",
    "EgoVehicle",
    "City3DSource",
    "CityDriveController",
    "render_city_frame",
    "render_city_hud",
    "world_to_ego",
    "world_vec_to_ego",
]

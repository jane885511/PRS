from typing import Any

__all__ = [
    "run_demo",
    "extract_poses_from_video",
]


def __getattr__(name: str) -> Any:
    if name == "run_demo":
        from .demo import run_demo
        return run_demo
    if name == "extract_poses_from_video":
        from .extract_poses import extract_poses_from_video
        return extract_poses_from_video
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

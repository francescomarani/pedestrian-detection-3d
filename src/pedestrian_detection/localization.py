"""Turn a 2D box in the image into a 3D position."""

from dataclasses import dataclass

import numpy as np

from .geometry import back_project, ground_depth, project

MIN_DEPTH, MAX_DEPTH = 5.0, 40.0  # [m] range in which people are reported
MIN_HEIGHT, MAX_HEIGHT = 1.2, 1.9  # [m]
MIN_POINT_DEPTH = 0.1  # [m] points closer than this cannot be projected reliably
RADAR_GATE = 0.5  # radar points are used within this fraction of the box diagonal


@dataclass
class Pedestrian:
    """One detected person."""

    position: np.ndarray  # point between the feet, camera frame [m]
    height: float  # [m]
    score: float  # score of the image detector, 0 to 1
    depth_source: str  # "lidar", "radar" or "ground_plane"


def lidar_points_in_box(
    box: list[int], points: np.ndarray, projection: np.ndarray, image_shape: tuple[int, ...]
) -> np.ndarray:
    """Camera-frame LiDAR points (4xN) that project inside the box and the image."""
    left, top, width, height = box
    points = points[:, points[2] > MIN_POINT_DEPTH]
    u, v = project(projection, points)
    image_height, image_width = image_shape[:2]
    inside = (u >= left) & (u <= left + width) & (v >= top) & (v <= top + height)
    inside &= (u >= 0) & (u < image_width) & (v >= 0) & (v < image_height)
    return points[:, inside]


def radar_points_near_box(box: list[int], points: np.ndarray, projection: np.ndarray) -> np.ndarray:
    """Camera-frame radar points (4xN) that project close to the box centre.

    Radar is much sparser than LiDAR, so the gate is a circle, not the box itself.
    """
    left, top, width, height = box
    points = points[:, points[2] > MIN_POINT_DEPTH]
    u, v = project(projection, points)
    distance = np.sqrt((u - (left + width / 2)) ** 2 + (v - (top + height / 2)) ** 2)
    return points[:, distance < RADAR_GATE * np.sqrt(width**2 + height**2)]


def localize(
    box: list[int],
    score: float,
    lidar: np.ndarray,
    radar: np.ndarray,
    ground_plane: np.ndarray | None,
    projection: np.ndarray,
    image_shape: tuple[int, ...],
) -> Pedestrian | None:
    """3D position of the person in `box`, or None if it cannot be placed in range.

    The depth is the median LiDAR depth inside the box. Without LiDAR points it is
    the median radar depth, and without radar points the depth at which the bottom
    of the box meets the ground.
    """
    left, top, width, height = box
    foot_u, foot_v = left + width // 2, top + height

    lidar_hits = lidar_points_in_box(box, lidar, projection, image_shape)
    radar_hits = radar_points_near_box(box, radar, projection)
    if lidar_hits.shape[1]:
        depth, source = np.median(lidar_hits[2]), "lidar"
    elif radar_hits.shape[1]:
        depth, source = np.median(radar_hits[2]), "radar"
    else:
        depth, source = None, "ground_plane"
        if ground_plane is not None:
            depth = ground_depth(foot_u, foot_v, ground_plane, projection)

    if depth is None or not MIN_DEPTH <= depth <= MAX_DEPTH:
        return None
    position = back_project(foot_u, foot_v, depth, projection).astype(np.float32)
    person_height = np.clip(height * depth / projection[1, 1], MIN_HEIGHT, MAX_HEIGHT)
    return Pedestrian(position, float(person_height), float(score), source)

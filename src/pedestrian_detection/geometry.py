"""Pinhole camera and ground plane geometry.

The camera frame has x to the right, y down and z forward, in metres. Image
coordinates are (u, v) in pixels. A projection matrix is 3x4.
"""

import numpy as np

PEDESTRIAN_FOOTPRINT = 0.5  # [m] length and width given to every detected person


def project(projection: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Project homogeneous camera points (4xN) to image coordinates (2xN)."""
    uvw = projection @ points
    return uvw[:2] / uvw[2]


def back_project(u: float, v: float, depth: float, projection: np.ndarray) -> np.ndarray:
    """Camera-frame point that is seen at pixel (u, v) at the given depth."""
    fx, fy = projection[0, 0], projection[1, 1]
    cx, cy = projection[0, 2], projection[1, 2]
    return np.array([(u - cx) * depth / fx, (v - cy) * depth / fy, depth])


def ground_depth(u: float, v: float, plane: np.ndarray, projection: np.ndarray) -> float | None:
    """Depth at which the ray through pixel (u, v) meets the plane ax + by + cz + d = 0.

    Returns None if the ray is parallel to the plane or meets it behind the camera.
    """
    ray = back_project(u, v, 1.0, projection)
    a, b, c, d = plane
    denominator = a * ray[0] + b * ray[1] + c
    if abs(denominator) < 1e-6:
        return None
    depth = -d / denominator
    return depth if depth > 0 else None


def image_box(position: np.ndarray, height: float, projection: np.ndarray) -> tuple[int, ...]:
    """Image rectangle (top, left, bottom, right) around a standing person.

    `position` is the point between the feet, in the camera frame. The person is a
    box of PEDESTRIAN_FOOTPRINT x PEDESTRIAN_FOOTPRINT x height.
    """
    half = PEDESTRIAN_FOOTPRINT / 2
    x, y, z = position
    corners = np.array(
        [
            [x + dx, y - dy, z + dz, 1.0]
            for dx in (-half, half)
            for dy in (0.0, height)
            for dz in (-half, half)
        ],
        dtype=np.float32,
    )
    u, v = np.round(project(projection, corners.T)).astype(int)
    return int(v.min()), int(u.min()), int(v.max()), int(u.max())

"""Synthetic scene: a camera like the dataset's, a flat road and one person."""

import numpy as np
import pytest

IMAGE_SHAPE = (1216, 1936, 3)
CAMERA_HEIGHT = 1.5  # [m] above the road
PERSON = np.array([2.0, CAMERA_HEIGHT, 15.0])  # point between the feet, camera frame
PERSON_HEIGHT = 1.7  # [m]
PROJECTION = np.array(
    [[1495.5, 0, 961.3, 0], [0, 1495.5, 624.9, 0], [0, 0, 1, 0]], dtype=np.float32
)
GROUND = np.array([0.0, 1.0, 0.0, -CAMERA_HEIGHT])  # y = CAMERA_HEIGHT


def cluster(center: np.ndarray, spread: tuple, count: int) -> np.ndarray:
    """Homogeneous 4xN points scattered symmetrically around `center`."""
    offsets = np.random.default_rng(0).uniform(-1, 1, (count // 2, 3)) * spread
    points = center + np.vstack([offsets, -offsets])
    return np.vstack([points.T, np.ones(len(points))]).astype(np.float32)


NO_POINTS = np.empty((4, 0), dtype=np.float32)


@pytest.fixture
def person_box() -> list[int]:
    """Image box [left, top, width, height] of the person, as a detector would give it."""
    fx, cx, cy = PROJECTION[0, 0], PROJECTION[0, 2], PROJECTION[1, 2]
    x, feet, z = PERSON
    height = round(PERSON_HEIGHT * fx / z)
    width = round(0.6 * fx / z)
    bottom = round(cy + fx * feet / z)
    center = round(cx + fx * x / z)
    return [center - width // 2, bottom - height, width, height]


@pytest.fixture
def body_points() -> np.ndarray:
    """LiDAR or radar returns from the body of the person."""
    middle = PERSON - [0, PERSON_HEIGHT / 2, 0]
    return cluster(middle, (0.2, 0.7, 0.15), 200)

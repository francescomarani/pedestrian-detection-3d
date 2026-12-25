"""Draw detections on the camera image and in bird's-eye view."""

import cv2
import numpy as np

from .geometry import image_box
from .localization import Pedestrian

GREEN, BLUE, ORANGE = (0, 255, 0), (180, 119, 31), (14, 127, 255)  # BGR
GREY, BLACK = (215, 215, 215), (40, 40, 40)
BEV_X_RANGE = (-26.0, 26.0)  # [m] left to right, the camera view at 40 m
BEV_Z_RANGE = (0.0, 42.0)  # [m] car to far


def draw_boxes(image: np.ndarray, people: list[Pedestrian], projection: np.ndarray) -> np.ndarray:
    """Copy of the image with the projected box of every detection."""
    canvas = image.copy()
    for person in people:
        top, left, bottom, right = image_box(person.position, person.height, projection)
        cv2.rectangle(canvas, (left, top), (right, bottom), GREEN, 3)
    return canvas


def draw_bev(
    people: list[Pedestrian], height: int, truth: list[np.ndarray] | None = None
) -> np.ndarray:
    """Top view with the car at the bottom. Annotated positions are drawn as rings."""
    scale = (height - 40) / (BEV_Z_RANGE[1] - BEV_Z_RANGE[0])  # [px/m]
    width = int((BEV_X_RANGE[1] - BEV_X_RANGE[0]) * scale) + 40
    canvas = np.full((height, width, 3), 255, dtype=np.uint8)

    def pixel(x: float, z: float) -> tuple[int, int]:
        return int(20 + (x - BEV_X_RANGE[0]) * scale), int(height - 20 - z * scale)

    def label(text: str, origin: tuple[int, int]) -> None:
        cv2.putText(canvas, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.45, BLACK, 1, cv2.LINE_AA)

    for z in range(0, int(BEV_Z_RANGE[1]) + 1, 10):
        cv2.line(canvas, pixel(BEV_X_RANGE[0], z), pixel(BEV_X_RANGE[1], z), GREY, 1)
        if z:
            label(f"{z} m", (pixel(BEV_X_RANGE[0], z)[0], pixel(0, z)[1] - 4))
    cv2.drawMarker(canvas, pixel(0, 0), ORANGE, cv2.MARKER_TRIANGLE_UP, 16, 3)
    for position in truth or []:
        cv2.circle(canvas, pixel(position[0], position[2]), 9, ORANGE, 2, cv2.LINE_AA)
    for person in people:
        center = pixel(person.position[0], person.position[2])
        cv2.circle(canvas, center, 5, BLUE, -1, cv2.LINE_AA)
    return canvas

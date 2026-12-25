"""The full detector, one frame at a time: image boxes, then 3D positions."""

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from .dataset import Frame
from .detector_2d import Detection
from .localization import Pedestrian, localize


def detect_pedestrians(
    frame: Frame, detect_boxes: Callable[[np.ndarray], list[Detection]]
) -> list[Pedestrian]:
    """All pedestrians of a frame. `detect_boxes` is a YoloDetector or a HogDetector."""
    found = (
        localize(
            box,
            score,
            frame.lidar,
            frame.radar,
            frame.ground_plane,
            frame.projection,
            frame.image.shape,
        )
        for box, score in detect_boxes(frame.image)
    )
    return [pedestrian for pedestrian in found if pedestrian is not None]


def save_detections(path: Path, detections: dict[int, list[Pedestrian]]) -> None:
    """Write detections per frame index to a JSON file."""
    content = {
        index: [{**vars(person), "position": person.position.tolist()} for person in people]
        for index, people in detections.items()
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(content, indent=1))


def load_detections(path: Path) -> dict[int, list[Pedestrian]]:
    """Read a file written by `save_detections`."""
    content = json.loads(Path(path).read_text())
    return {
        int(index): [
            Pedestrian(**{**person, "position": np.array(person["position"], dtype=np.float32)})
            for person in people
        ]
        for index, people in content.items()
    }

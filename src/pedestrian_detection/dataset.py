"""Read frames of the View-of-Delft dataset (KITTI-style folder layout)."""

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

GROUND_PLANES_FILE = Path(__file__).parents[2] / "third_party" / "ground_planes.json"

# Radar returns kept, in the radar frame (x forward, z up) [m]
RADAR_MIN_X = 3.0
RADAR_MIN_Z, RADAR_MAX_Z = -0.5, 3.0


@dataclass
class Frame:
    """All sensor data of one moment. Point clouds are 4xN, in the camera frame."""

    index: int
    image: np.ndarray  # H x W x 3, BGR
    projection: np.ndarray  # 3x4, camera frame to image
    lidar: np.ndarray
    radar: np.ndarray
    ground_plane: np.ndarray | None  # [a, b, c, d], camera frame


@dataclass
class Label:
    """One annotated pedestrian."""

    box: tuple[int, int, int, int]  # (top, left, bottom, right) in the image [px]
    position: np.ndarray  # point between the feet, camera frame [m]


def read_calibration(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Camera projection matrix (3x4) and sensor-to-camera transform (4x4)."""
    lines = path.read_text().splitlines()

    def matrix(line: str) -> np.ndarray:
        return np.array(line.split()[1:], dtype=np.float32).reshape(3, 4)

    last_row = np.array([[0, 0, 0, 1]], dtype=np.float32)
    return matrix(lines[2]), np.vstack([matrix(lines[5]), last_row])


def to_camera(points: np.ndarray, transform: np.ndarray) -> np.ndarray:
    """Move sensor points (N x >=3) into the camera frame as homogeneous 4xN."""
    homogeneous = np.ones((4, len(points)), dtype=np.float32)
    homogeneous[:3] = points[:, :3].T
    return transform @ homogeneous


class ViewOfDelft:
    """Access to a local copy of the dataset.

    `root` is the folder that contains `lidar/` and `radar/` (in the download:
    `view_of_delft_PUBLIC`).
    """

    def __init__(self, root: Path, ground_planes: Path = GROUND_PLANES_FILE):
        self.lidar_dir = Path(root) / "lidar" / "training"
        self.radar_dir = Path(root) / "radar" / "training"
        if not self.lidar_dir.is_dir():
            raise FileNotFoundError(f"No View-of-Delft data: {self.lidar_dir} does not exist")
        planes = json.loads(Path(ground_planes).read_text())
        self.ground_planes = {int(index): np.asarray(plane) for index, plane in planes.items()}

    def frame(self, index: int) -> Frame:
        name = f"{index:05}"
        image_path = self.lidar_dir / "image_2" / f"{name}.jpg"
        image = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
        if image is None:
            raise FileNotFoundError(f"Cannot read {image_path}")

        projection, camera_from_lidar = read_calibration(self.lidar_dir / "calib" / f"{name}.txt")
        _, camera_from_radar = read_calibration(self.radar_dir / "calib" / f"{name}.txt")

        lidar = np.fromfile(self.lidar_dir / "velodyne" / f"{name}.bin", dtype=np.float32)
        lidar = lidar.reshape(-1, 4)  # x, y, z, reflectance
        radar = np.fromfile(self.radar_dir / "velodyne" / f"{name}.bin", dtype=np.float32)
        radar = radar.reshape(-1, 7)  # x, y, z, RCS, v_r, v_r_compensated, time
        x, z = radar[:, 0], radar[:, 2]
        radar = radar[(z > RADAR_MIN_Z) & (z < RADAR_MAX_Z) & (x > RADAR_MIN_X)]

        return Frame(
            index=index,
            image=image,
            projection=projection,
            lidar=to_camera(lidar, camera_from_lidar),
            radar=to_camera(radar, camera_from_radar),
            ground_plane=self.ground_planes.get(index),
        )

    def pedestrian_labels(self, index: int) -> list[Label]:
        """Annotated pedestrians of a frame (training and validation frames only)."""
        labels = []
        for line in (self.lidar_dir / "label_2" / f"{index:05}.txt").read_text().splitlines():
            fields = line.split()
            if fields[0] != "Pedestrian":
                continue
            left, top, right, bottom = (int(float(value)) for value in fields[4:8])
            position = np.array(fields[11:14], dtype=np.float32)
            labels.append(Label((top, left, bottom, right), position))
        return labels

"""Frame loading from a small dataset folder written on the fly."""

import json

import cv2
import numpy as np
import pytest
from conftest import IMAGE_SHAPE, PERSON, PROJECTION

from pedestrian_detection.dataset import ViewOfDelft
from pedestrian_detection.pipeline import detect_pedestrians, load_detections, save_detections

# LiDAR frame: x forward, y left, z up
CAMERA_FROM_LIDAR = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], dtype=float)


def calibration_text(transform):
    def line(name, matrix):
        return f"{name}: " + " ".join(str(v) for v in np.ravel(matrix))

    names = ["P0", "P1", "P2", "P3", "R0_rect", "Tr_velo_to_cam"]
    matrices = [PROJECTION] * 4 + [np.eye(3), transform]
    return "\n".join(line(n, m) for n, m in zip(names, matrices, strict=True))


@pytest.fixture
def dataset(tmp_path):
    for sensor in ("lidar", "radar"):
        folder = tmp_path / sensor / "training"
        for name in ("calib", "velodyne", "image_2", "label_2"):
            (folder / name).mkdir(parents=True)
        (folder / "calib" / "00007.txt").write_text(calibration_text(CAMERA_FROM_LIDAR))

    x, y, z = PERSON
    on_body = [z, -x, -(y - 0.85)]  # the person, in sensor coordinates
    training = tmp_path / "lidar" / "training"
    np.array([on_body + [0.5]], dtype=np.float32).tofile(training / "velodyne" / "00007.bin")
    radar = [[z, -x, 0.0, 0, 0, 0, 0], [1.0, 0, 0, 0, 0, 0, 0], [10.0, 0, 5.0, 0, 0, 0, 0]]
    np.array(radar, dtype=np.float32).tofile(tmp_path / "radar/training/velodyne/00007.bin")
    cv2.imwrite(str(training / "image_2" / "00007.jpg"), np.zeros(IMAGE_SHAPE, np.uint8))
    (training / "label_2" / "00007.txt").write_text(
        f"Car 0 0 0 1 2 3 4 1.5 1.8 4.0 0 1.5 20 0 1\n"
        f"Pedestrian 1 0 0 10.7 20.2 30.9 90.1 1.7 0.5 0.5 {x} {y} {z} 0 1\n"
    )
    planes = tmp_path / "planes.json"
    planes.write_text(json.dumps({"7": [0, 1, 0, -y]}))
    return ViewOfDelft(tmp_path, planes)


def test_frame_is_loaded_in_the_camera_frame(dataset):
    frame = dataset.frame(7)

    assert frame.lidar.shape == (4, 1)
    assert frame.lidar[:3, 0] == pytest.approx([PERSON[0], PERSON[1] - 0.85, PERSON[2]])
    assert frame.radar.shape == (4, 1)  # the near and the high return are filtered out
    assert frame.ground_plane.tolist() == [0, 1, 0, -PERSON[1]]


def test_only_pedestrian_labels_are_read(dataset):
    [label] = dataset.pedestrian_labels(7)

    assert label.box == (20, 10, 90, 30)
    assert label.position == pytest.approx(PERSON)


def test_detections_survive_a_round_trip(dataset, person_box, tmp_path):
    people = detect_pedestrians(dataset.frame(7), lambda image: [(person_box, 0.7)])
    save_detections(tmp_path / "out.json", {7: people})

    [loaded] = load_detections(tmp_path / "out.json")[7]

    assert loaded.position.tolist() == people[0].position.tolist()
    assert (loaded.height, loaded.score, loaded.depth_source) == (people[0].height, 0.7, "lidar")

import numpy as np

from pedestrian_detection.detector_2d import yolo_person_boxes


def row(cx, cy, w, h, person=0.0, car=0.0):
    return [cx, cy, w, h, 1.0, person, 0.0, car]


def test_only_confident_people_survive_and_duplicates_are_suppressed():
    output = np.array(
        [
            row(0.50, 0.5, 0.10, 0.4, person=0.9),
            row(0.51, 0.5, 0.10, 0.4, person=0.6),  # same person again
            row(0.20, 0.5, 0.10, 0.4, person=0.5),
            row(0.80, 0.5, 0.10, 0.4, person=0.1),  # too weak
            row(0.35, 0.5, 0.10, 0.4, car=0.9),  # not a person
        ],
        dtype=np.float32,
    )

    found = yolo_person_boxes([output], width=1000, height=500)

    assert [box for box, _ in found] == [[450, 150, 100, 200], [150, 150, 100, 200]]
    assert np.allclose([score for _, score in found], [0.9, 0.5])


def test_no_detections():
    assert yolo_person_boxes([np.zeros((3, 8), dtype=np.float32)], 100, 100) == []

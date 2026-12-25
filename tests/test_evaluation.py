import numpy as np
import pytest
from conftest import PERSON, PERSON_HEIGHT, PROJECTION

from pedestrian_detection.dataset import Label
from pedestrian_detection.evaluation import evaluate_bev, evaluate_image, mean_average_precision
from pedestrian_detection.geometry import image_box
from pedestrian_detection.localization import Pedestrian


def person(offset_x, score):
    position = (PERSON + [offset_x, 0, 0]).astype(np.float32)
    return Pedestrian(position, PERSON_HEIGHT, score, "lidar")


def test_bird_eye_view_rewards_close_detections():
    truth = [[Label((0, 0, 1, 1), PERSON.astype(np.float32))]]

    curves = evaluate_bev([[person(1.5, 0.9)]], truth)

    assert curves[2.0][0].tolist() == [1.0, 1.0]  # within 2 m: precision and recall 1
    assert curves[1.0][0].tolist() == [0.0, 0.0]


def test_image_evaluation_of_a_perfect_and_a_false_detection():
    box = image_box(person(0, 1).position, PERSON_HEIGHT, PROJECTION)
    truth = [[Label(box, PERSON.astype(np.float32))]]

    curves = evaluate_image([[person(0, 0.95), person(6, 0.45)]], truth, [PROJECTION])

    assert curves[0.5][0].tolist() == [0.5, 1.0]  # both kept
    assert curves[0.5][5].tolist() == [1.0, 1.0]  # the weak false one is gone
    assert curves[0.5][10].tolist() == [1.0, 0.0]  # nothing left
    assert mean_average_precision(curves) == pytest.approx(10 / 11)  # IoU > 1 is impossible

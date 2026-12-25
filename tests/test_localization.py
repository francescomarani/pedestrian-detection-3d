import numpy as np
import pytest
from conftest import (
    GROUND,
    IMAGE_SHAPE,
    NO_POINTS,
    PERSON,
    PERSON_HEIGHT,
    PROJECTION,
    cluster,
)

from pedestrian_detection.localization import localize


def run(box, lidar=NO_POINTS, radar=NO_POINTS, ground=GROUND):
    return localize(box, 0.8, lidar, radar, ground, PROJECTION, IMAGE_SHAPE)


@pytest.mark.parametrize(
    ("source", "sensors"),
    [("lidar", ("lidar",)), ("radar", ("radar",)), ("ground_plane", ())],
)
def test_person_is_placed_at_the_right_point(person_box, body_points, source, sensors):
    found = run(person_box, **{name: body_points for name in sensors})

    assert found.depth_source == source
    assert found.position == pytest.approx(PERSON, abs=0.05)
    assert found.height == pytest.approx(PERSON_HEIGHT, abs=0.02)
    assert found.score == 0.8


def test_lidar_wins_over_radar_and_background_outliers_are_ignored(person_box, body_points):
    wall = cluster(np.array([4.0, 0.0, 30.0]), (0.1, 0.1, 0.1), 40)

    found = run(person_box, lidar=np.hstack([body_points, wall]), radar=wall)

    assert found.depth_source == "lidar"
    assert found.position[2] == pytest.approx(PERSON[2], abs=0.1)


@pytest.mark.parametrize("depth", [4.0, 41.0])
def test_people_outside_5_to_40_m_are_dropped(depth):
    center = np.array([0.0, 0.0, depth])
    assert run([911, 575, 100, 100], lidar=cluster(center, (0.01, 0.01, 0.01), 10)) is None


@pytest.mark.parametrize(("box_height", "expected"), [(30, 1.2), (600, 1.9)])
def test_height_is_limited(box_height, expected):
    points = cluster(np.array([0.0, 0.0, 10.0]), (0.01, 0.01, 0.01), 10)
    box = [911, int(625 - box_height / 2), 100, box_height]

    assert run(box, lidar=points).height == pytest.approx(expected)


def test_box_above_the_horizon_without_points_is_dropped():
    assert run([900, 100, 50, 100]) is None


def test_missing_ground_plane_is_not_an_error(person_box):
    assert run(person_box, ground=None) is None

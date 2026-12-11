import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from experiments.scs_transfer.zhang_planner import (
    StaticObstacle,
    StaticPathInfeasible,
    plan_static_path,
)


EGO_LENGTH_M = 4.6
EGO_WIDTH_M = 1.852
ROAD_EDGES_M = (-1.75, 5.25)
FIRST_CAR = StaticObstacle(27.7, 32.3, -0.926, 0.926, 0.45)
SECOND_CAR = StaticObstacle(77.7, 82.3, 2.574, 4.426, 0.45)


def _plan(road, *obstacles):
    return plan_static_path(
        start_s_m=0.0, end_s_m=116.0, start_l_m=0.0,
        road_bounds_m=road, ego_length_m=EGO_LENGTH_M, ego_width_m=EGO_WIDTH_M,
        obstacles=obstacles,
    )


def _sample_footprints(path):
    s = np.linspace(path.s_m[0], path.s_m[-1], 1161)
    lateral, slope, _ = path.evaluate(s)
    yaw = np.arctan(slope)
    forward = np.column_stack((np.cos(yaw), np.sin(yaw)))
    left = np.column_stack((-np.sin(yaw), np.cos(yaw)))
    center = np.column_stack((s, lateral))
    half_length, half_width = EGO_LENGTH_M / 2.0, EGO_WIDTH_M / 2.0
    corners = np.stack(
        [center + f * half_length * forward + l * half_width * left
         for f, l in ((-1, -1), (1, -1), (1, 1), (-1, 1))],
        axis=1,
    )
    return corners, [Polygon(chassis) for chassis in corners]


@pytest.mark.parametrize("mirror", (1, -1))
def test_static_path_clears_both_vehicles_and_returns_to_start_lane(mirror):
    # Mirror the layout to verify lateral signs follow the road and footprints.
    road = ROAD_EDGES_M if mirror > 0 else (-ROAD_EDGES_M[1], -ROAD_EDGES_M[0])
    other_car = SECOND_CAR if mirror > 0 else StaticObstacle(
        SECOND_CAR.min_s_m, SECOND_CAR.max_s_m, -SECOND_CAR.max_l_m,
        -SECOND_CAR.min_l_m, SECOND_CAR.clearance_m,
    )
    path = _plan(road, FIRST_CAR, other_car)
    corners, chassis = _sample_footprints(path)
    assert np.all(corners[..., 1] >= road[0]) and np.all(corners[..., 1] <= road[1])
    for obstacle in (FIRST_CAR, other_car):
        footprint = box(obstacle.min_s_m, obstacle.min_l_m, obstacle.max_s_m, obstacle.max_l_m)
        assert min(polygon.distance(footprint) for polygon in chassis) >= obstacle.clearance_m - 2e-5
    assert path.evaluate(30.0)[0] * mirror > 1.75
    assert np.max(np.abs(corners[650, :, 1])) < 1.75
    before = path.evaluate(np.nextafter(path.s_m[1:], -np.inf))
    after = path.evaluate(path.s_m[1:])
    np.testing.assert_allclose(before, after, atol=2e-5)
    assert np.max(np.abs(path.second_derivative)) <= 0.02 + 2e-5
    np.testing.assert_allclose(path.evaluate(116.0), (0.0, 0.0, 0.0), atol=2e-5)


def test_static_path_keeps_clear_of_pedestrian_within_ego_lane():
    obstacle = StaticObstacle(29.65, 30.35, 1.05, 1.75, 0.5)
    path = _plan((-1.75, 1.75), obstacle)
    corners, chassis = _sample_footprints(path)
    assert np.max(np.abs(corners[..., 1])) < 1.75
    center = Point(30.0, 1.4)
    assert min(polygon.distance(center) - 0.35 for polygon in chassis) >= 0.5 - 2e-5


def test_static_path_reports_blocked_and_too_sharp_corridors():
    with pytest.raises(StaticPathInfeasible, match="no corridor wide enough"):
        _plan((-1.75, 1.75), FIRST_CAR)
    with pytest.raises(StaticPathInfeasible, match="pose and curvature"):
        _plan(ROAD_EDGES_M, StaticObstacle(3.0, 8.0, -0.926, 0.926))

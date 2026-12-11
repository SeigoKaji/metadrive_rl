"""Check chassis sampling and passage criteria for the Zhang probe."""

from types import SimpleNamespace

import numpy as np
import pytest

from experiments.scs_transfer.zhang_metrics import avoidance_task_success, planned_path_clearance


def test_planned_clearance_rotates_the_spawn_chassis_and_uses_the_pedestrian_circle():
    lane = SimpleNamespace(start=(0.0, 0.0), heading_theta_at=lambda _: 0.0, width_at=lambda _: 3.5)
    ego = SimpleNamespace(
        position=(5.0, 0.0), heading_theta=np.pi / 2,
        bounding_box=((4.0, -2.0), (6.0, -2.0), (6.0, 2.0), (4.0, 2.0)),
    )
    pedestrian = SimpleNamespace(id="pedestrian", position=(12.0, 2.0), RADIUS=0.35, HEIGHT=1.75)
    manager = SimpleNamespace(
        pedestrians=[pedestrian],
        records=[{"pedestrian_id": pedestrian.id, "speed_kmh": 0.0, "spawn_lateral_m": 2.0,
                  "lane_index": ("a", "b", 0), "distance_m": 7.0}],
    )
    env = SimpleNamespace(
        geometry=SimpleNamespace(path=SimpleNamespace(lanes=(lane,))),
        avoidance_path=SimpleNamespace(total_length=15.0, position_at=lambda s: (5.0 + s, 0.0),
                                       heading_at=lambda _: 0.0),
        unwrapped=SimpleNamespace(participant_scene="02", agent=ego,
                                  engine=SimpleNamespace(static_pedestrian_manager=manager)),
    )

    result = planned_path_clearance(env, interval_m=0.2)

    assert result["planned_clearance_samples"] == 76
    assert result["planned_clearance_sample_interval_m"] == 0.2
    assert result["planned_minimum_clearance_m"] == pytest.approx(2.0 - 1.0 - 0.35)
    assert result["planned_participant_minimum_clearances_m"] == [result["planned_minimum_clearance_m"]]


@pytest.mark.parametrize(
    ("scene", "changes", "success"),
    [
        ("01", {"success": False, "termination_reason": "wrong_lane_arrival"}, True),
        ("01", {"termination_reason": "crash_object"}, False),
        ("01", {"minimum_clearance_m": 0.0}, False),
        ("02", {"minimum_clearance_m": 0.50}, True),
        ("02", {"minimum_clearance_m": 0.49}, False),
        ("02", {"passed_in_start_lane": False}, False),
        ("07", {"return_to_start_lane": {"before_second_participant": True}}, True),
        ("07", {"return_to_start_lane": {"before_second_participant": False}}, False),
        ("07", {"return_to_start_lane": None}, False),
        ("01", {"crash_vehicle": True}, False),
    ],
)
def test_avoidance_success_checks_the_scene_specific_requirements(scene, changes, success):
    evaluation = {
        "participant_scene": scene,
        "crash_vehicle": False,
        "crash_human": False,
        "out_of_road": False,
        "termination_reason": "success",
        "passed_all_participants": True,
        "goal_reached": True,
        "passed_in_start_lane": True,
        "minimum_clearance_m": 0.8,
        **changes,
    }

    assert avoidance_task_success(evaluation) is success

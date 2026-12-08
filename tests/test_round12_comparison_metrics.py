import pytest

from experiments.scs_transfer.round12_comparison import _first_outer_departure


@pytest.mark.parametrize(("direction", "outer_offset"), [("X-R", -2.0), ("X-L", 2.0)])
def test_first_outer_departure_after_inner_departure_through_exit(direction, outer_offset):
    rows = [
        {"step": 0, "in_target_lane": True, "lateral_offset_m": 0.0},
        {"step": 1, "in_target_lane": False, "lateral_offset_m": -outer_offset},
        {"step": 2, "in_target_lane": True, "lateral_offset_m": outer_offset / 2},
        {"step": 3, "in_target_lane": False, "lateral_offset_m": 0.0},
        {"step": 4, "in_target_lane": False, "lateral_offset_m": outer_offset},
        {"step": 5, "in_target_lane": False, "lateral_offset_m": outer_offset * 2},
    ]

    assert _first_outer_departure(rows, direction, exit_step=3) is None
    assert _first_outer_departure(rows, direction, exit_step=4) is rows[4]
    assert _first_outer_departure(rows, direction, exit_step=None) is rows[4]

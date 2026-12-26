"""Tests for pure-computation verification tools in room_tools.py."""

from __future__ import annotations

import pytest

from room_tools import solve_state_space


def test_three_jug_problem_min_pours_6() -> None:
    result = solve_state_space(start=(8, 0, 0), capacities=(8, 5, 3), target=4)
    assert result["min_pours"] == 6
    assert result["truncated"] is False
    path = result["path"]
    assert isinstance(path, list)
    assert len(path) == 7
    assert path[0] == (8, 0, 0)
    assert 4 in path[-1]


def test_unreachable_target_returns_none() -> None:
    result = solve_state_space(start=(4, 0), capacities=(4, 2), target=3)
    assert result["min_pours"] is None
    assert result["path"] == []
    assert result["truncated"] is False


def test_max_nodes_truncates_search() -> None:
    result = solve_state_space(
        start=(8, 0, 0),
        capacities=(8, 5, 3),
        target=4,
        max_nodes=2,
    )
    assert result["min_pours"] is None
    assert result["path"] == []
    assert result["truncated"] is True
    assert result["nodes_explored"] == 2


@pytest.mark.parametrize(
    ("start", "capacities"),
    [
        ((8, 0), (8, 5, 3)),
        ((9, 0, 0), (8, 5, 3)),
        ((-1, 0, 0), (8, 5, 3)),
        ((0, 0, 0), (8, 0, 3)),
    ],
)
def test_invalid_inputs_raise_value_error(
    start: tuple[int, ...], capacities: tuple[int, ...]
) -> None:
    with pytest.raises(ValueError):
        solve_state_space(start=start, capacities=capacities, target=4)

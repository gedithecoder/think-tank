"""Pure-computation verification tools for Think Tank Room agents."""

from __future__ import annotations

from collections import Counter, deque
import heapq


def solve_state_space(
    start: tuple[int, ...],
    capacities: tuple[int, ...],
    target: int,
    max_nodes: int = 200000,
) -> dict[str, object]:
    """Perform BFS over jug-pouring states to find minimum pours to reach target."""
    if not capacities:
        raise ValueError("capacities must not be empty.")
    if any(isinstance(c, bool) or not isinstance(c, int) or c <= 0 for c in capacities):
        raise ValueError("All capacities must be positive integers.")
    if len(start) != len(capacities):
        raise ValueError("start must have the same length as capacities.")
    for s, c in zip(start, capacities):
        if isinstance(s, bool) or not isinstance(s, int) or s < 0 or s > c:
            raise ValueError("Each start value must be an integer between 0 and its capacity.")
    if isinstance(target, bool) or not isinstance(target, int):
        raise ValueError("target must be an integer.")
    if isinstance(max_nodes, bool) or not isinstance(max_nodes, int) or max_nodes <= 0:
        raise ValueError("max_nodes must be a positive integer.")

    start_state = tuple(start)
    if target in start_state:
        return {
            "min_pours": 0,
            "path": [start_state],
            "nodes_explored": 1,
            "truncated": False,
        }

    queue: deque[tuple[int, ...]] = deque([start_state])
    parent: dict[tuple[int, ...], tuple[int, ...] | None] = {start_state: None}
    nodes_explored = 1
    num_jugs = len(capacities)

    while queue:
        state = queue.popleft()
        for i in range(num_jugs):
            if state[i] == 0:
                continue
            for j in range(num_jugs):
                if i == j or state[j] == capacities[j]:
                    continue
                pour = min(state[i], capacities[j] - state[j])
                nxt = list(state)
                nxt[i] -= pour
                nxt[j] += pour
                nxt_state = tuple(nxt)
                if nxt_state in parent:
                    continue

                if nodes_explored >= max_nodes:
                    return {
                        "min_pours": None,
                        "path": [],
                        "nodes_explored": nodes_explored,
                        "truncated": True,
                    }

                parent[nxt_state] = state
                nodes_explored += 1

                if target in nxt_state:
                    path: list[tuple[int, ...]] = []
                    cur: tuple[int, ...] | None = nxt_state
                    while cur is not None:
                        path.append(cur)
                        cur = parent[cur]
                    path.reverse()
                    return {
                        "min_pours": len(path) - 1,
                        "path": path,
                        "nodes_explored": nodes_explored,
                        "truncated": False,
                    }

                queue.append(nxt_state)

    return {
        "min_pours": None,
        "path": [],
        "nodes_explored": nodes_explored,
        "truncated": False,
    }


def bridge_solve(times: list[int]) -> dict[str, object]:
    """Find the minimum crossing time and sequence for the bridge-and-lantern problem."""
    if not times or any(isinstance(t, bool) or not isinstance(t, int) or t <= 0 for t in times):
        raise ValueError("times must be a non-empty list of positive integers.")

    n = len(times)
    full_mask = (1 << n) - 1
    start_state = (full_mask, 0)  # (near_mask, lantern_side: 0=near, 1=far)
    goal_state = (0, 1)

    dist: dict[tuple[int, int], int] = {start_state: 0}
    prev: dict[tuple[int, int], tuple[tuple[int, int], dict[str, object]] | None] = {
        start_state: None
    }
    heap: list[tuple[int, int, int]] = [(0, full_mask, 0)]

    while heap:
        cost, near_mask, lantern = heapq.heappop(heap)
        state = (near_mask, lantern)
        if cost > dist.get(state, float("inf")):
            continue
        if state == goal_state:
            sequence: list[dict[str, object]] = []
            cur: tuple[int, int] | None = goal_state
            while cur is not None and prev[cur] is not None:
                parent_state, step = prev[cur]  # type: ignore[misc]
                sequence.append(step)
                cur = parent_state
            sequence.reverse()
            return {"min_time": cost, "sequence": sequence}

        if lantern == 0:
            avail = [i for i in range(n) if (near_mask >> i) & 1]
            direction = "forward"
            next_lantern = 1
        else:
            avail = [i for i in range(n) if not ((near_mask >> i) & 1)]
            direction = "back"
            next_lantern = 0

        groups: list[tuple[int, ...]] = [(i,) for i in avail]
        for idx_a in range(len(avail)):
            for idx_b in range(idx_a + 1, len(avail)):
                groups.append((avail[idx_a], avail[idx_b]))

        for grp in groups:
            move_mask = 0
            for idx in grp:
                move_mask |= 1 << idx
            next_near = near_mask ^ move_mask
            step_cost = max(times[idx] for idx in grp)
            next_cost = cost + step_cost
            next_state = (next_near, next_lantern)
            if next_cost < dist.get(next_state, float("inf")):
                dist[next_state] = next_cost
                prev[next_state] = (
                    state,
                    {"crossers": [times[idx] for idx in grp], "direction": direction},
                )
                heapq.heappush(heap, (next_cost, next_near, next_lantern))

    raise ValueError("No valid crossing sequence exists.")


def bridge_check(times: list[int], sequence: list[dict[str, object]]) -> dict[str, object]:
    """Replay a proposed bridge-crossing sequence and return validity, total time, and error."""
    if not times or any(isinstance(t, bool) or not isinstance(t, int) or t <= 0 for t in times):
        return {"valid": False, "total": 0, "error": "Invalid times list."}
    if not isinstance(sequence, list) or not sequence:
        return {"valid": False, "total": 0, "error": "Sequence must be a non-empty list."}

    near = Counter(times)
    far: Counter[int] = Counter()
    lantern_on_near = True
    total = 0

    for step_num, step in enumerate(sequence, start=1):
        if not isinstance(step, dict):
            return {"valid": False, "total": total, "error": f"Step {step_num} must be an object."}
        direction = step.get("direction")
        crossers = step.get("crossers")
        if direction not in ("forward", "back"):
            return {
                "valid": False,
                "total": total,
                "error": f"Step {step_num} has invalid direction '{direction}'.",
            }
        expected_dir = "forward" if lantern_on_near else "back"
        if direction != expected_dir:
            return {
                "valid": False,
                "total": total,
                "error": f"Step {step_num}: lantern is not on the {direction} departure side.",
            }
        if not isinstance(crossers, list) or not (1 <= len(crossers) <= 2):
            return {
                "valid": False,
                "total": total,
                "error": f"Step {step_num} must have 1 or 2 crossers.",
            }
        src = near if lantern_on_near else far
        dst = far if lantern_on_near else near
        step_counts = Counter(crossers)
        for person, needed in step_counts.items():
            if isinstance(person, bool) or not isinstance(person, int) or src[person] < needed:
                return {
                    "valid": False,
                    "total": total,
                    "error": f"Step {step_num}: person {person} is not on the departure side.",
                }
        for person in crossers:
            src[person] -= 1
            dst[person] += 1
        total += max(crossers)
        lantern_on_near = not lantern_on_near

    if sum(near.values()) > 0:
        return {
            "valid": False,
            "total": total,
            "error": "People were left behind on the near side.",
        }

    return {"valid": True, "total": total, "error": None}

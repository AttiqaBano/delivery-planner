"""
Module 4 - routing inside each vehicle  (OWNER: Member B)

Interface contract (agreed in docs/PROJECT_PLAN.md, section 5)
--------------------------------------------------------------
    solve_route(group, orders, dm, vehicle, method) -> List[int]

* group   : indices into `orders` assigned to this vehicle by Member A
* orders  : the admitted orders (order i <-> matrix row i+1, row 0 = depot)
* dm      : planner.shortest_paths.DistanceMatrix
* vehicle : planner.models.Vehicle
* returns : the same indices, in visiting order (a permutation of `group`)

Member A ships two BASELINE routers so the full pipeline already runs end to
end.  Member B adds the real methods in tsp.py and registers them in
ROUTERS below:  'held_karp', 'nearest_neighbour', 'two_opt', 'or_opt'.
"""

from __future__ import annotations

from typing import Callable, Dict, List

from . import tsp


def _as_assigned(group, orders, dm, vehicle) -> List[int]:
    """Baseline 1: visit in the order the assignment produced (sweep order)."""
    return list(group)


def _by_ready_time(group, orders, dm, vehicle) -> List[int]:
    """Baseline 2: earliest time window first (ignores distance completely)."""
    return sorted(group, key=lambda i: (orders[i].ready, orders[i].due))


ROUTERS: Dict[str, Callable] = {
    "as_assigned": _as_assigned,
    "by_ready": _by_ready_time,
    # ---- Member B: uncomment / add once implemented in tsp.py ----
    # "nearest_neighbour": tsp.nearest_neighbour,
    # "two_opt":           tsp.nn_two_opt,
    # "or_opt":            tsp.nn_two_opt_or_opt,
    # "held_karp":         tsp.held_karp,
    # "auto":              tsp.auto,   # exact if small, heuristic otherwise
}


def solve_route(group, orders, dm, vehicle, method: str = "by_ready") -> List[int]:
    if method not in ROUTERS:
        raise ValueError(
            f"router {method!r} not available yet. Available: {sorted(ROUTERS)}"
        )
    route = ROUTERS[method](list(group), orders, dm, vehicle)
    assert sorted(route) == sorted(group), "router must return a permutation of its group"
    return route

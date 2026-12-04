"""
Shared utility (written by Member A, used by Member B's routing + evaluation).

simulate_route() turns an ORDER OF STOPS into a TIMED SCHEDULE:
  leave depot at t0 -> drive -> (wait if early) -> serve -> ... -> back to depot

Time-window rule (soft windows):
  * arriving before `ready`  -> driver waits until `ready`
  * arriving after  `due`    -> allowed, but counts as lateness (minutes late)
Lateness is what the customer stakeholder cares about; travel time is what
the company cares about; finish time vs. shift end is what the driver cares
about.  Member B combines these in the objective (planner/routing/objective.py).
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .models import Order, Vehicle
from .shortest_paths import DistanceMatrix


def simulate_route(
    route: Sequence[int],
    orders: Sequence[Order],
    dm: DistanceMatrix,
    vehicle: Vehicle = None,
    t0: float = 0.0,
) -> Dict:
    """route = list of indices into `orders` (order i is matrix row i+1).  O(len(route))."""
    t = t0
    prev = 0
    travel = wait = late = 0.0
    late_count = 0
    arrivals: List[float] = []
    for i in route:
        row = i + 1
        leg = dm.t(prev, row)
        travel += leg
        t += leg
        o = orders[i]
        if t < o.ready:
            wait += o.ready - t
            t = o.ready
        arrivals.append(t)
        if t > o.due:
            late += t - o.due
            late_count += 1
        t += o.service
        prev = row
    back = dm.t(prev, 0) if route else 0.0
    travel += back
    t += back
    overtime = max(0.0, t - vehicle.shift_end) if vehicle else 0.0
    return {
        "arrivals": arrivals,
        "travel_min": travel,
        "wait_min": wait,
        "lateness_min": late,
        "late_count": late_count,
        "finish_min": t,
        "overtime_min": overtime,
        "load_kg": sum(orders[i].weight for i in route),
    }

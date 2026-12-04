"""
End-to-end pipeline (skeleton by Member A, routing stage filled by Member B).

    Instance
      |  0. validate input, one Dijkstra from the depot -> reject unreachable orders
      |  Module 3a  admission  (knapsack DP)      -> which orders to serve
      |  Module 2   distance matrix (Dijkstra)    -> travel times between stops
      |  Module 3b  assignment (sweep + relocate) -> which vehicle serves which order
      |  Module 4   routing    (Member B)         -> visiting order per vehicle
      v  schedule simulation + metrics            -> Plan

Each stage is timed separately so experiments can see where time goes.
Every rejected order carries a reason (see REASONS).
"""

from __future__ import annotations

import json
import math
import time
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from . import admission as adm
from .assignment import assign, assignment_stats
from .models import Instance, Order
from .routing import solve_route
from .schedule import simulate_route
from .shortest_paths import DistanceMatrix, build_distance_matrix, dijkstra

REASONS = {
    "unreachable": "no road connects the customer to the depot",
    "not_admitted": "fleet capacity full - lower priority/value than the admitted orders",
    "no_van_room": "fits the fleet in total, but no single van had room left",
}


@dataclass
class Plan:
    admitted: List[Order]
    rejected: List[Order]
    dm: DistanceMatrix
    groups: List[List[int]]
    routes: List[List[int]]
    schedules: List[Dict]
    timings: Dict[str, float] = field(default_factory=dict)
    assign_stats: Dict = field(default_factory=dict)
    reasons: Dict[int, str] = field(default_factory=dict)     # order id -> REASONS key

    def summary(self) -> Dict:
        s = self.schedules
        served = [self.admitted[i] for r in self.routes for i in r]
        return {
            "orders_total": len(self.admitted) + len(self.rejected),
            "orders_served": len(served),
            "orders_rejected": len(self.rejected),
            "rejected_by_reason": dict(Counter(self.reasons.values())),
            "critical_rejected": sum(o.priority == 3 for o in self.rejected),
            "value_served": adm.total_value(served),
            "total_travel_min": round(sum(x["travel_min"] for x in s), 1),
            "total_lateness_min": round(sum(x["lateness_min"] for x in s), 1),
            "late_deliveries": sum(x["late_count"] for x in s),
            "max_finish_min": round(max((x["finish_min"] for x in s), default=0.0), 1),
            "total_overtime_min": round(sum(x["overtime_min"] for x in s), 1),
            "load_std_kg": round(self.assign_stats.get("load_std", 0.0), 2),
            "timings_s": {k: round(v, 4) for k, v in self.timings.items()},
        }

    def to_dict(self, inst: Instance) -> Dict:
        """Everything Member B / the report needs, as plain JSON-able data."""
        vans = []
        for k, (route, sch, veh) in enumerate(zip(self.routes, self.schedules, inst.vehicles)):
            stops = []
            for pos, i in enumerate(route):
                o = self.admitted[i]
                arr = sch["arrivals"][pos]
                stops.append({
                    "order_id": o.id, "node": o.node, "weight_kg": o.weight,
                    "priority": o.priority, "window": [o.ready, o.due],
                    "arrival_min": round(arr, 1), "late_min": round(max(0.0, arr - o.due), 1),
                })
            vans.append({
                "vehicle": veh.id, "capacity_kg": veh.capacity,
                "load_kg": round(sch["load_kg"], 2), "stops": stops,
                "travel_min": round(sch["travel_min"], 1), "finish_min": round(sch["finish_min"], 1),
                "overtime_min": round(sch["overtime_min"], 1),
            })
        rejected = [{"order_id": o.id, "priority": o.priority, "weight_kg": o.weight,
                     "reason": self.reasons.get(o.id, "")} for o in self.rejected]
        return {"summary": self.summary(), "reasons_legend": REASONS,
                "vehicles": vans, "rejected": rejected}

    def save(self, path: str, inst: Instance) -> None:
        with open(path, "w") as f:
            json.dump(self.to_dict(inst), f, indent=2)


def plan(
    inst: Instance,
    admission: str = "dp",
    sp_method: str = "dijkstra",
    assignment: str = "sweep",
    router: str = "by_ready",
    fill: float = 0.95,
    keep_paths: bool = False,
    workers: Optional[int] = None,
    tol: float = 0.10,
) -> Plan:
    """fill    = fraction of fleet capacity the admission step may use.  The 5%
                 slack absorbs bin-packing fragmentation (orders can't be split
                 between vehicles, so aggregate capacity is an optimistic bound).
       workers = CPU processes for the distance matrix (None = automatic).
       tol     = fairness band for the relocate local search (+-10% of fair share)."""
    inst.validate()
    T: Dict[str, float] = {}
    reasons: Dict[int, str] = {}

    # 0. one Dijkstra from the depot: finds unreachable customers and gives
    #    the depot distances for the admission tie-break.  O((V+E) log V)
    t = time.perf_counter()
    dist0, _ = dijkstra(inst.graph, inst.depot)
    reachable = [o for o in inst.orders if math.isfinite(dist0[o.node])]
    unreachable = [o for o in inst.orders if not math.isfinite(dist0[o.node])]
    for o in unreachable:
        reasons[o.id] = "unreachable"
    depot_dist = {o.id: dist0[o.node] for o in reachable}
    T["reachability"] = time.perf_counter() - t

    t = time.perf_counter()
    admitted, not_admitted = adm.admit(reachable, inst.fleet_capacity * fill, admission, depot_dist)
    for o in not_admitted:
        reasons[o.id] = "not_admitted"
    rejected = unreachable + not_admitted
    T["admission"] = time.perf_counter() - t

    t = time.perf_counter()
    nodes = [inst.depot] + [o.node for o in admitted]
    dm = build_distance_matrix(inst.graph, nodes, sp_method, keep_paths=keep_paths, workers=workers)
    T["distance_matrix"] = time.perf_counter() - t

    t = time.perf_counter()
    groups, unplaced = assign(assignment, admitted, inst.vehicles, dm, inst.graph.coords, inst.depot, tol)
    T["assignment"] = time.perf_counter() - t
    if unplaced:
        # orders that fit in aggregate but not in any single vehicle -> reject.
        # Rebuild indices so order i still <-> matrix row i+1.
        drop = set(unplaced)
        keep = [i for i in range(len(admitted)) if i not in drop]
        remap = {old: new for new, old in enumerate(keep)}
        for i in unplaced:
            reasons[admitted[i].id] = "no_van_room"
        rejected = rejected + [admitted[i] for i in unplaced]
        admitted = [admitted[i] for i in keep]
        groups = [[remap[i] for i in g] for g in groups]
        rows = [0] + [i + 1 for i in keep]
        dm = DistanceMatrix([inst.depot] + [o.node for o in admitted],
                            dm.D[rows][:, rows], dm._parents)

    t = time.perf_counter()
    routes = [solve_route(g, admitted, dm, v, router) for g, v in zip(groups, inst.vehicles)]
    T["routing"] = time.perf_counter() - t

    schedules = [simulate_route(r, admitted, dm, v) for r, v in zip(routes, inst.vehicles)]
    T["total"] = sum(T.values())
    stats = assignment_stats(groups, admitted, inst.vehicles, dm.D)
    return Plan(admitted, rejected, dm, groups, routes, schedules, T, stats, reasons)

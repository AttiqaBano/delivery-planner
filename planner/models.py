"""
Core data model shared by every module (Member A + Member B).

Units used everywhere in the project
------------------------------------
* distance  : kilometres (km)
* time      : minutes from the start of the shift (t = 0 is shift start)
* weight    : kilograms (kg)

Formal model (see docs/PROJECT_PLAN.md, section 2)
---------------------------------------------------
G = (V, E, c)          road network, c(u, v) = travel time in minutes
d in V                 depot node
O = {o_1 .. o_n}       orders, each o_i = (node, w_i, [a_i, b_i], s_i, p_i)
K vehicles             each with capacity Q and shift length T
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Tuple

# value (reward) of serving an order, by priority class.
# 1 = standard, 2 = express, 3 = critical (e.g. medicine)
PRIORITY_VALUE: Dict[int, int] = {1: 1, 2: 3, 3: 8}


@dataclass
class Graph:
    """Undirected weighted road network stored as an adjacency list.

    adj[u] is a list of (v, travel_time_minutes, length_km) tuples.
    Adjacency list => O(V + E) memory, which is what makes Dijkstra
    feasible on 10k+ node cities (an adjacency matrix would be O(V^2)).
    """

    coords: List[Tuple[float, float]]
    adj: List[List[Tuple[int, float, float]]]

    @property
    def n(self) -> int:
        return len(self.coords)

    @property
    def m(self) -> int:
        """Number of undirected edges."""
        return sum(len(a) for a in self.adj) // 2

    def add_edge(self, u: int, v: int, minutes: float, km: float) -> None:
        self.adj[u].append((v, minutes, km))
        self.adj[v].append((u, minutes, km))
        self.__dict__.pop("_tadj", None)      # invalidate cache

    def time_adj(self) -> List[List[Tuple[int, float]]]:
        """Cached adjacency with travel time only - a slimmer inner loop for
        Dijkstra (pure engineering speed-up, same O() complexity)."""
        if "_tadj" not in self.__dict__:
            self.__dict__["_tadj"] = [[(v, t) for v, t, _ in a] for a in self.adj]
        return self.__dict__["_tadj"]

    def max_speed_km_per_min(self) -> float:
        """Fastest speed on any edge; used by the A* heuristic (admissible)."""
        best = 0.0
        for u in range(self.n):
            for _v, t, km in self.adj[u]:
                if t > 0:
                    best = max(best, km / t)
        return best


@dataclass
class Order:
    id: int
    node: int            # graph node where the customer is
    weight: float        # kg
    ready: float         # earliest delivery time a_i (min)
    due: float           # latest delivery time b_i (min)
    service: float       # minutes spent at the customer
    priority: int        # 1 standard, 2 express, 3 critical

    @property
    def value(self) -> int:
        return PRIORITY_VALUE[self.priority]


@dataclass
class Vehicle:
    id: int
    capacity: float      # kg
    shift_end: float     # minutes (shift length T)


@dataclass
class Instance:
    graph: Graph
    depot: int
    orders: List[Order]
    vehicles: List[Vehicle]
    meta: Dict = field(default_factory=dict)

    @property
    def fleet_capacity(self) -> float:
        return sum(v.capacity for v in self.vehicles)

    @property
    def total_demand(self) -> float:
        return sum(o.weight for o in self.orders)

    # ------------------------------------------------------------ checks
    def validate(self) -> None:
        """Raise ValueError with a clear message if the input makes no sense.
        (Unreachable customers are NOT an error - the pipeline rejects them.)"""
        n = self.graph.n
        errors = []
        if not (0 <= self.depot < n):
            errors.append(f"depot {self.depot} is not a node of the graph (0..{n - 1})")
        if not self.vehicles:
            errors.append("no vehicles")
        for v in self.vehicles:
            if v.capacity <= 0:
                errors.append(f"vehicle {v.id}: capacity must be > 0 (got {v.capacity})")
            if v.shift_end <= 0:
                errors.append(f"vehicle {v.id}: shift_end must be > 0 (got {v.shift_end})")
        seen = set()
        for o in self.orders:
            if o.id in seen:
                errors.append(f"duplicate order id {o.id}")
            seen.add(o.id)
            if not (0 <= o.node < n):
                errors.append(f"order {o.id}: node {o.node} is not in the graph")
            if o.weight <= 0:
                errors.append(f"order {o.id}: weight must be > 0 (got {o.weight})")
            if o.ready > o.due:
                errors.append(f"order {o.id}: time window starts after it ends ({o.ready} > {o.due})")
            if o.service < 0:
                errors.append(f"order {o.id}: negative service time")
            if o.priority not in PRIORITY_VALUE:
                errors.append(f"order {o.id}: priority must be 1, 2 or 3 (got {o.priority})")
        for u in range(n):
            for _v, t, km in self.graph.adj[u]:
                if t < 0 or km < 0:
                    errors.append(f"road {u}-{_v} has a negative length/time")
                    break
        if errors:
            more = f" (+{len(errors) - 10} more)" if len(errors) > 10 else ""
            raise ValueError("invalid instance:\n  - " + "\n  - ".join(errors[:10]) + more)

    # ------------------------------------------------------------ I/O
    def to_json(self, path: str) -> None:
        data = {
            "meta": self.meta,
            "depot": self.depot,
            "coords": self.graph.coords,
            "edges": [
                (u, v, t, km)
                for u in range(self.graph.n)
                for v, t, km in self.graph.adj[u]
                if u < v
            ],
            "orders": [asdict(o) for o in self.orders],
            "vehicles": [asdict(v) for v in self.vehicles],
        }
        with open(path, "w") as f:
            json.dump(data, f)

    @staticmethod
    def from_json(path: str) -> "Instance":
        with open(path) as f:
            data = json.load(f)
        coords = [tuple(c) for c in data["coords"]]
        g = Graph(coords=coords, adj=[[] for _ in coords])
        for u, v, t, km in data["edges"]:
            g.add_edge(int(u), int(v), float(t), float(km))
        return Instance(
            graph=g,
            depot=int(data["depot"]),
            orders=[Order(**o) for o in data["orders"]],
            vehicles=[Vehicle(**v) for v in data["vehicles"]],
            meta=data.get("meta", {}),
        )

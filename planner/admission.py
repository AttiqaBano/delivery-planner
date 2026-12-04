"""
Module 3a (Member A) - order admission (which orders do we serve today?).

On busy days total demand exceeds what the fleet can carry.  The company
wants to serve the orders that matter most.  Ignoring geography for a
moment, choosing the subset S of orders that

        maximise   sum_{i in S} value_i
        subject to sum_{i in S} weight_i <= C      (C = usable fleet capacity)

is exactly the 0/1 knapsack problem: NP-hard in general, but weakly
NP-hard - it has a pseudo-polynomial DP in O(n * W) where W = C in
integer units.  We discretise weights to 0.5 kg so W stays small
(e.g. 8 vehicles x 150 kg = 1,200 kg -> W = 2,400 units).

Stakeholder rule: critical orders (priority 3) are *must-serve*.  They are
admitted first and their weight is removed from C before the DP.

Implemented:
  * knapsack_dp      - exact, O(n W) time, O(n W) bits for the choice table;
                       among equally valuable choices prefers orders near the depot
  * greedy_density   - sort by value/weight, O(n log n), alternative #1
                       (classic 1/2-approximation when combined with best single item)
  * brute_force      - O(2^n), alternative #2, only to validate the DP (n <= 20)
"""

from __future__ import annotations

import math
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import numpy as np

from .models import Order

UNIT_KG = 0.5   # weight discretisation step


def _units(w: float) -> int:
    # round UP so a rounded solution can never exceed the real capacity
    return int(math.ceil(w / UNIT_KG - 1e-9))


def _split_must_serve(orders: List[Order], capacity: float):
    must = [o for o in orders if o.priority == 3]
    rest = [o for o in orders if o.priority != 3]
    must.sort(key=lambda o: o.weight)
    used, taken, dropped = 0.0, [], []
    for o in must:                      # even critical orders may not all fit
        if used + o.weight <= capacity:
            taken.append(o)
            used += o.weight
        else:
            dropped.append(o)
    return taken, rest, dropped, capacity - used


TIE_SCALE = 100   # resolution of the distance tie-breaker (0..100 per order)


def _tie_scores(rest: List[Order], depot_dist: Optional[Dict[int, float]]) -> List[int]:
    """Secondary score in [0, TIE_SCALE]: 100 for the order nearest the depot,
    0 for the farthest.  All zeros when no distances are given."""
    if not depot_dist or not rest:
        return [0] * len(rest)
    d = [depot_dist[o.id] for o in rest]
    dmin, dmax = min(d), max(d)
    span = (dmax - dmin) or 1.0
    return [int(round(TIE_SCALE * (dmax - x) / span)) for x in d]


def knapsack_dp(
    orders: List[Order], capacity: float, depot_dist: Optional[Dict[int, float]] = None
) -> Tuple[List[Order], List[Order]]:
    """Exact 0/1 knapsack.  Returns (admitted, rejected).

    Geography-aware tie-break (optional `depot_dist`: order id -> minutes from
    the depot).  The DP maximises the combined integer value
        value'_i = value_i * M + tie_i,   tie_i in [0, 100],  M = 100 * n + 1
    Because the tie scores of ALL orders together sum to at most 100 * n < M,
    one extra unit of real priority value always outweighs every possible
    tie-break gain.  So the result is still optimal for priority value
    (lexicographic objective), and among the equally valuable choices it
    prefers orders close to the depot -> shorter routes.

    Space trick: the value table is a single 1-D row (O(W)), iterated
    backwards so each item is used at most once.  To reconstruct WHICH items
    were chosen we also keep a boolean choice table keep[i][c] (n x W bits,
    numpy bool => 1 byte each: 1,000 orders x 2,400 = 2.4 MB).
    """
    must, rest, dropped, cap_left = _split_must_serve(orders, capacity)
    W = int(math.floor(cap_left / UNIT_KG + 1e-9))
    if W <= 0 or not rest:
        return must, rest + dropped

    n = len(rest)
    wt = [_units(o.weight) for o in rest]
    M = TIE_SCALE * n + 1
    val = [o.value * M + t for o, t in zip(rest, _tie_scores(rest, depot_dist))]
    best = np.zeros(W + 1, dtype=np.int64)
    keep = np.zeros((n, W + 1), dtype=bool)
    for i in range(n):
        w, v = wt[i], val[i]
        if w > W:
            continue
        # vectorised version of: for c in W..w: best[c] = max(best[c], best[c-w]+v)
        cand = best[: W + 1 - w] + v
        better = cand > best[w:]
        keep[i, w:] = better
        best[w:] = np.where(better, cand, best[w:])

    # backtrack
    chosen = [False] * n
    c = W
    for i in range(n - 1, -1, -1):
        if keep[i, c]:
            chosen[i] = True
            c -= wt[i]
    admitted = must + [o for o, ch in zip(rest, chosen) if ch]
    rejected = dropped + [o for o, ch in zip(rest, chosen) if not ch]
    return admitted, rejected


def greedy_density(
    orders: List[Order], capacity: float, depot_dist: Optional[Dict[int, float]] = None
) -> Tuple[List[Order], List[Order]]:
    """Greedy by value per kg (sorting); ties -> nearer the depot first.
    Fast but not optimal."""
    must, rest, dropped, cap_left = _split_must_serve(orders, capacity)
    dd = depot_dist or {}
    rest = sorted(rest, key=lambda o: (-o.value / o.weight, dd.get(o.id, 0.0)))
    admitted, rejected = list(must), list(dropped)
    W = int(math.floor(cap_left / UNIT_KG + 1e-9))   # same discretisation as the DP
    used = 0
    for o in rest:
        if used + _units(o.weight) <= W:
            admitted.append(o)
            used += _units(o.weight)
        else:
            rejected.append(o)
    return admitted, rejected


def brute_force(orders: List[Order], capacity: float, depot_dist=None) -> Tuple[List[Order], List[Order]]:
    """Try every subset - only for validating the DP on tiny inputs."""
    must, rest, dropped, cap_left = _split_must_serve(orders, capacity)
    if len(rest) > 20:
        raise ValueError("brute force limited to 20 optional orders")
    best_v, best_set = -1, ()
    for r in range(len(rest) + 1):
        for comb in combinations(range(len(rest)), r):
            w = sum(_units(rest[i].weight) for i in comb) * UNIT_KG
            if w <= cap_left + 1e-9:
                v = sum(rest[i].value for i in comb)
                if v > best_v:
                    best_v, best_set = v, comb
    s = set(best_set)
    admitted = must + [rest[i] for i in sorted(s)]
    rejected = dropped + [rest[i] for i in range(len(rest)) if i not in s]
    return admitted, rejected


def admit_all(orders: List[Order], capacity: float, depot_dist=None) -> Tuple[List[Order], List[Order]]:
    """No admission control (used when demand already fits)."""
    return list(orders), []


METHODS = {
    "dp": knapsack_dp,
    "greedy": greedy_density,
    "brute": brute_force,
    "all": admit_all,
}


def admit(orders: List[Order], capacity: float, method: str = "dp",
          depot_dist: Optional[Dict[int, float]] = None):
    if method not in METHODS:
        raise ValueError(f"unknown admission method {method!r}")
    if sum(o.weight for o in orders) <= capacity and method != "brute":
        return list(orders), []          # everything fits - nothing to decide
    return METHODS[method](orders, capacity, depot_dist)


def total_value(orders: List[Order]) -> int:
    return sum(o.value for o in orders)

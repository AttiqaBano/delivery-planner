"""
Module 4 - single-vehicle routing (TSP with soft time windows)
OWNER: Member B  -  everything in this file is TO DO.

The sub-problem: given one vehicle's stops (from Member A's assignment),
find the visiting order that minimises  objective(route)  (see objective.py).
TSP is NP-hard, so Member B must combine an EXACT method for small routes
with HEURISTICS for large ones, and compare them.

All functions share the signature used by planner.routing.solve_route:
    f(group, orders, dm, vehicle) -> List[int]     (a permutation of group)

Helpful things Member A already provides:
    dm.t(i, j)                               travel time between matrix rows
    order index i  <->  matrix row i + 1     (row 0 = depot)
    planner.schedule.simulate_route(route, orders, dm, vehicle)
        -> dict with travel_min, lateness_min, finish_min, overtime_min ...
"""

from __future__ import annotations

from typing import List


def nearest_neighbour(group, orders, dm, vehicle) -> List[int]:
    """TODO (B): greedy construction. Start at depot (row 0), repeatedly go to
    the closest unvisited stop.  O(m^2).  Optionally break ties / penalise
    stops whose time window has already closed."""
    raise NotImplementedError("Member B: implement nearest_neighbour")


def two_opt(route, orders, dm, vehicle) -> List[int]:
    """TODO (B): 2-opt local search - reverse a segment route[i..j] whenever it
    lowers the objective; repeat until no improving move.  O(m^2) per pass."""
    raise NotImplementedError("Member B: implement two_opt")


def or_opt(route, orders, dm, vehicle) -> List[int]:
    """TODO (B): Or-opt - move a chain of 1-3 consecutive stops to another
    position.  Good at fixing time-window violations that 2-opt can't."""
    raise NotImplementedError("Member B: implement or_opt")


def nn_two_opt(group, orders, dm, vehicle) -> List[int]:
    """TODO (B): nearest_neighbour followed by two_opt."""
    raise NotImplementedError


def nn_two_opt_or_opt(group, orders, dm, vehicle) -> List[int]:
    """TODO (B): nearest_neighbour -> two_opt -> or_opt."""
    raise NotImplementedError


def held_karp(group, orders, dm, vehicle) -> List[int]:
    """TODO (B): exact Bellman-Held-Karp DP over subsets.
    dp[S][j] = best cost of starting at the depot, visiting set S, ending at j.
    O(2^m * m^2) time, O(2^m * m) memory -> only for m <= ~12-13 stops.
    Used (a) as the exact solver for small routes and (b) to measure the
    optimality gap of the heuristics in the experiments."""
    raise NotImplementedError("Member B: implement held_karp")


def auto(group, orders, dm, vehicle) -> List[int]:
    """TODO (B): held_karp if len(group) <= threshold else nn_two_opt_or_opt."""
    raise NotImplementedError

"""
Module 5 - multi-stakeholder objective  (OWNER: Member B)  -  TO DO

Three stakeholders want different things (this is the "conflicting
requirements" criterion of the project):

    company   -> low total travel time (fuel, wages)
    customers -> low lateness, especially for express/critical orders
    drivers   -> no overtime, similar workloads

A route's cost is a weighted sum of the numbers simulate_route() returns:

    cost = a * travel_min
         + b * sum_i(priority_weight_i * minutes_late_i)
         + c * overtime_min

Member B defines a few PROFILES (weight vectors) and shows in experiments
how the plan changes - e.g. 'company' profile gives shortest routes but more
late deliveries, 'customer' profile the opposite.
"""

from __future__ import annotations

PROFILES = {
    # TODO (B): tune these and justify them in the report
    "balanced": {"travel": 1.0, "late": 2.0, "overtime": 5.0},
    "company":  {"travel": 1.0, "late": 0.5, "overtime": 2.0},
    "customer": {"travel": 0.3, "late": 5.0, "overtime": 2.0},
    "driver":   {"travel": 0.5, "late": 1.0, "overtime": 20.0},
}


def route_cost(route, orders, dm, vehicle, profile: str = "balanced") -> float:
    """TODO (B): call planner.schedule.simulate_route and combine the parts
    using PROFILES[profile] (lateness weighted by order priority)."""
    raise NotImplementedError("Member B: implement route_cost")

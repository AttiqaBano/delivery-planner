"""
Command-line entry point.

    python main.py generate --grid 50 --orders 200 --vehicles 8 --out data/city50_200.json
    python main.py plan --instance data/city50_200.json --plot results/plan.png --save results/plan.json
    python main.py demo            # generate + plan in one go
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from planner.assignment import METHODS as ASSIGN_METHODS
from planner.generator import generate_instance
from planner.models import Instance
from planner.pipeline import plan
from planner.routing import ROUTERS
from planner.visualize import plot_city_and_clusters


def cmd_generate(a):
    inst = generate_instance(a.grid, a.orders, a.vehicles, a.capacity, a.seed)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    inst.to_json(a.out)
    print(f"saved {a.out}: {inst.graph.n} nodes, {inst.graph.m} roads, "
          f"{len(inst.orders)} orders, demand {inst.total_demand:.0f} kg, "
          f"fleet capacity {inst.fleet_capacity:.0f} kg")


def _run(inst, a):
    try:
        p = plan(inst, a.admission, a.sp, a.assign, a.router, workers=a.workers, tol=a.tol)
    except ValueError as e:          # bad input -> clear message, no traceback
        sys.exit(f"error: {e}")
    print(json.dumps(p.summary(), indent=2))
    if a.save:
        os.makedirs(os.path.dirname(a.save) or ".", exist_ok=True)
        p.save(a.save, inst)
        print(f"full plan (routes, arrival times, rejected orders + reasons) saved to {a.save}")
    if a.plot:
        os.makedirs(os.path.dirname(a.plot) or ".", exist_ok=True)
        plot_city_and_clusters(inst, p, a.plot,
                               f"{a.assign} assignment, {len(p.admitted)} orders, {len(inst.vehicles)} vehicles")
        print(f"plot saved to {a.plot}")


def cmd_plan(a):
    if not os.path.exists(a.instance):
        sys.exit(f"error: instance file {a.instance!r} not found - create one with 'python main.py generate'")
    _run(Instance.from_json(a.instance), a)


def cmd_demo(a):
    inst = generate_instance(a.grid, a.orders, a.vehicles, a.capacity, a.seed)
    print(f"city: {inst.graph.n} intersections, {inst.graph.m} roads | "
          f"{len(inst.orders)} orders, demand {inst.total_demand:.0f} kg vs "
          f"fleet {inst.fleet_capacity:.0f} kg")
    _run(inst, a)


def _plan_args(p):
    p.add_argument("--admission", default="dp", choices=["dp", "greedy", "all"])
    p.add_argument("--sp", default="dijkstra",
                   choices=["dijkstra", "dijkstra_full", "bellman_ford", "floyd_warshall", "astar"])
    p.add_argument("--assign", default="sweep", choices=ASSIGN_METHODS)
    p.add_argument("--router", default="by_ready", choices=sorted(ROUTERS))
    p.add_argument("--workers", type=int, default=None,
                   help="CPU processes for the distance matrix (default: automatic, 1 = no parallelism)")
    p.add_argument("--tol", type=float, default=0.10,
                   help="fairness band for van loads in the relocate step (0.10 = +-10%%)")
    p.add_argument("--plot", default=None, help="save a PNG map of the assignment")
    p.add_argument("--save", default=None, help="save the full plan as JSON")


def _gen_args(p):
    p.add_argument("--grid", type=int, default=50, help="city is grid x grid intersections")
    p.add_argument("--orders", type=int, default=200)
    p.add_argument("--vehicles", type=int, default=8)
    p.add_argument("--capacity", type=float, default=150.0, help="kg per vehicle")
    p.add_argument("--seed", type=int, default=42)


def main():
    ap = argparse.ArgumentParser(description="Smart Last-Mile Delivery Planner")
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("generate", help="create a city + orders instance")
    _gen_args(g)
    g.add_argument("--out", default="data/instance.json")
    g.set_defaults(func=cmd_generate)
    p = sub.add_parser("plan", help="plan deliveries for a saved instance")
    p.add_argument("--instance", required=True)
    _plan_args(p)
    p.set_defaults(func=cmd_plan)
    d = sub.add_parser("demo", help="generate + plan in one go")
    _gen_args(d)
    _plan_args(d)
    d.set_defaults(func=cmd_demo)
    a = ap.parse_args()
    a.func(a)


if __name__ == "__main__":
    main()

"""
Experiment A1 - many-to-many shortest paths.

Q1: which algorithm builds the k x k distance matrix fastest as the city grows?
Q2: how does the chosen method scale with k (number of stops) at fixed city size?
Q3: does measured time follow the theoretical complexity?

All timings here are single-core (workers=1) so the algorithms are compared
fairly; the parallel speed-up is measured separately in exp4.

Run:  python experiments/exp1_shortest_paths.py  [--quick]
"""

import math
import sys

import numpy as np

from common import COLORS, MARKERS, plt, save, style, timeit, write_csv
from planner.generator import generate_city, generate_orders
from planner.shortest_paths import build_distance_matrix

QUICK = "--quick" in sys.argv
GRIDS = [20, 30, 40, 50, 70, 100] if not QUICK else [20, 30, 40]
K_ORDERS = 50
# skip methods where they become impractically slow (that's itself a result)
LIMITS = {"dijkstra": 10**9, "dijkstra_full": 10**9, "astar": 2500,
          "bellman_ford": 1600, "floyd_warshall": 2500}
METHODS = list(LIMITS)
LABEL = {"dijkstra": "Dijkstra + early stop (chosen)", "dijkstra_full": "Dijkstra (full)",
         "astar": "A* per pair", "bellman_ford": "Bellman-Ford", "floyd_warshall": "Floyd-Warshall"}


def part1():
    rows = []
    for grid in GRIDS:
        g = generate_city(grid, grid, seed=grid)
        depot = 0
        nodes = [depot] + [o.node for o in generate_orders(g, depot, K_ORDERS, seed=grid)]
        ref = None
        for m in METHODS:
            if g.n > LIMITS[m]:
                continue
            rep = 1 if m in ("bellman_ford", "floyd_warshall", "astar") else 5
            sec, dm = timeit(build_distance_matrix, g, nodes, m, repeat=rep, workers=1)
            if ref is None:
                ref = dm.D
            assert np.allclose(dm.D, ref), f"{m} disagrees"
            mem_mb = (g.n * g.n * 8 if m == "floyd_warshall" else (g.n + 2 * g.m) * 24) / 1e6
            rows.append({"grid": grid, "V": g.n, "E": g.m, "k": len(nodes), "method": m,
                         "seconds": round(sec, 4), "approx_mem_MB": round(mem_mb, 2)})
            print(f"  V={g.n:6d}  {m:15s} {sec:8.3f}s")
    write_csv("A1_sp_vs_city_size.csv", rows)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for c, m in enumerate(METHODS):
        pts = [(r["V"], r["seconds"]) for r in rows if r["method"] == m]
        ax.plot(*zip(*pts), marker=MARKERS[c], color=COLORS[c], linewidth=2, markersize=7, label=LABEL[m])
    ax.set_xscale("log")
    ax.set_yscale("log")
    style(ax, f"Building a {K_ORDERS + 1}x{K_ORDERS + 1} travel-time matrix",
          "intersections in city (V, log scale)", "seconds (log scale)")
    ax.legend(fontsize=8, frameon=False)
    save(fig, "A1_sp_vs_city_size.png")
    return rows


def part2():
    g = generate_city(50, 50, seed=1)
    rows = []
    for k in [25, 50, 100, 200, 400]:
        nodes = [0] + [o.node for o in generate_orders(g, 0, k, seed=k)]
        for m in ["dijkstra", "dijkstra_full"]:
            sec, _ = timeit(build_distance_matrix, g, nodes, m, repeat=5, workers=1)
            rows.append({"V": g.n, "k": len(nodes), "method": m, "seconds": round(sec, 4)})
            print(f"  k={len(nodes):4d}  {m:15s} {sec:7.3f}s")
    write_csv("A1_sp_vs_k.csv", rows)

    # theory: time = c * k * (V+E) log V  -> fit c on the full-Dijkstra points
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for c, m in enumerate(["dijkstra", "dijkstra_full"]):
        pts = [(r["k"], r["seconds"]) for r in rows if r["method"] == m]
        ax.plot(*zip(*pts), marker=MARKERS[c], color=COLORS[c], linewidth=2, markersize=7, label=LABEL[m])
    full = [(r["k"], r["seconds"]) for r in rows if r["method"] == "dijkstra_full"]
    work = lambda k: k * (g.n + 2 * g.m) * math.log2(g.n)
    cfit = sum(s for _, s in full) / sum(work(k) for k, _ in full)
    ks = [k for k, _ in full]
    ax.plot(ks, [cfit * work(k) for k in ks], linestyle="--", color="#666666", linewidth=1.5,
            label="theory  c·k·(V+E)·log V")
    style(ax, f"Matrix build time vs number of stops (V = {g.n})", "stops k (depot + orders)", "seconds")
    ax.legend(fontsize=8, frameon=False)
    save(fig, "A1_sp_vs_k.png")
    return rows


if __name__ == "__main__":
    print("A1 part 1: city size")
    part1()
    print("A1 part 2: number of stops")
    part2()

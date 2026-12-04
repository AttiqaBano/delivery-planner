"""
How many CPU processes should the distance matrix use on THIS computer?

Times the matrix for a medium and a large city with 1, 2, 4 (and all) workers.
"first run" includes starting the worker processes (slow on Windows);
"reused" is a second matrix with the same, already-running workers.

Run (from the project folder):   python experiments/bench_workers.py
Takes about 1-2 minutes.
"""

import os
import time

from common import write_csv
from planner import shortest_paths as sp
from planner.generator import generate_city, generate_orders

CASES = [(70, 300), (100, 500)]     # (grid, orders): 4,900 and 10,000 intersections


def main():
    counts = sorted({1, 2, 4, os.cpu_count() or 1})
    print(f"this computer reports {os.cpu_count()} logical CPUs\n")
    rows = []
    for grid, n in CASES:
        g = generate_city(grid, grid, seed=1)
        nodes = [0] + [o.node for o in generate_orders(g, 0, n, seed=2)]
        print(f"city {g.n} intersections, {len(nodes)} stops")
        for w in counts:
            if sp._POOL is not None:          # make every setting pay its own start-up
                sp._POOL.shutdown()
                sp._POOL = None
            t = time.perf_counter()
            sp.build_distance_matrix(g, nodes, workers=w)
            first = time.perf_counter() - t
            t = time.perf_counter()
            sp.build_distance_matrix(g, nodes, workers=w)
            reused = time.perf_counter() - t
            rows.append({"V": g.n, "stops": len(nodes), "workers": w,
                         "first_run_s": round(first, 3), "reused_s": round(reused, 3)})
            print(f"   workers={w:2d}   first run {first:6.2f} s   reused {reused:6.2f} s")
        best = min((r for r in rows if r["V"] == g.n), key=lambda r: r["first_run_s"])
        print(f"   -> fastest here: workers={best['workers']}\n")
    write_csv("bench_workers.csv", rows)
    print("Use the fastest value with:  python main.py demo --workers N")


if __name__ == "__main__":      # required on Windows for multiprocessing
    main()
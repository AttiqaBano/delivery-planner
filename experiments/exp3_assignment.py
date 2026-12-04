"""
Experiment A3 - assigning orders to vehicles.

Compares balanced sweep + relocate (chosen), balanced sweep alone, classic
sweep without balancing, nearest-seed and FFD bin packing on:
  * route-cost proxy  = sum of MST(depot + cluster)   (company wants low)
  * longest route proxy = max MST over vehicles        (makespan)
  * load std-dev (kg)                                 (drivers want low)
  * orders left unplaced                              (customers want 0)
  * run time

Run:  python experiments/exp3_assignment.py
"""

import statistics

from common import COLORS, MARKERS, plt, save, style, timeit, write_csv
from planner import assignment as A
from planner.generator import generate_instance
from planner.shortest_paths import build_distance_matrix

METHODS = ["sweep", "sweep_basic", "sweep_unbalanced", "nearest_seed", "ffd"]
LABEL = {"sweep": "balanced sweep + relocate (chosen)", "sweep_basic": "balanced sweep, no relocate",
         "sweep_unbalanced": "sweep, fill to capacity",
         "nearest_seed": "nearest seed (k-center)", "ffd": "first-fit decreasing"}
SIZES = [(100, 4), (200, 8), (400, 16), (800, 32)]   # (orders, vehicles)
SEEDS = range(5)


def main():
    rows = []
    for n, K in SIZES:
        for seed in SEEDS:
            # capacity chosen so demand is ~85% of fleet capacity (admission already done)
            inst = generate_instance(grid=50, n_orders=n, n_vehicles=K, capacity=1.0, seed=seed)
            cap = inst.total_demand / (0.85 * K)
            for v in inst.vehicles:
                v.capacity = cap
            dm = build_distance_matrix(inst.graph, [inst.depot] + [o.node for o in inst.orders])
            for m in METHODS:
                sec, (groups, left) = timeit(A.assign, m, inst.orders, inst.vehicles, dm,
                                             inst.graph.coords, inst.depot, repeat=3)
                st = A.assignment_stats(groups, inst.orders, inst.vehicles, dm.D)
                rows.append({"n": n, "K": K, "seed": seed, "method": m,
                             "mst_total": round(st["mst_total"], 1), "mst_max": round(st["mst_max"], 1),
                             "load_std": round(st["load_std"], 2), "unplaced": len(left),
                             "seconds": round(sec, 5)})
        for m in METHODS:
            sub = [r for r in rows if r["n"] == n and r["method"] == m]
            print(f"  n={n:4d} K={K:2d} {m:17s} MST {statistics.mean(r['mst_total'] for r in sub):8.1f}  "
                  f"maxMST {statistics.mean(r['mst_max'] for r in sub):6.1f}  "
                  f"loadSD {statistics.mean(r['load_std'] for r in sub):6.2f}  "
                  f"unplaced {statistics.mean(r['unplaced'] for r in sub):4.1f}  "
                  f"{statistics.median(r['seconds'] for r in sub) * 1000:7.2f} ms")
    write_csv("A3_assignment.csv", rows)

    ns = [n for n, _ in SIZES]

    def series(m, key):
        return [statistics.mean(r[key] for r in rows if r["n"] == n and r["method"] == m) for n in ns]

    for key, title, ylabel, fname in [
        ("mst_total", "Route-cost proxy: total MST of all clusters (lower = shorter routes)",
         "total MST travel time (min)", "A3_assignment_cost.png"),
        ("load_std", "Workload imbalance between drivers (lower = fairer)",
         "std-dev of vehicle load (kg)", "A3_assignment_balance.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        for c, m in enumerate(METHODS):
            ax.plot(ns, series(m, key), marker=MARKERS[c], color=COLORS[c], lw=2, ms=7, label=LABEL[m])
        style(ax, title, "orders n  (vehicles K = n / 25)", ylabel)
        ax.set_ylim(bottom=0)
        ax.legend(frameon=False, fontsize=8)
        save(fig, fname)


if __name__ == "__main__":
    main()

"""
Experiment A4 - does Part A meet its performance targets?

Times each Part-A stage of the pipeline (median of 3 runs per case) (admission, distance matrix,
assignment) on growing instances.  Routing uses the baseline router here;
Member B repeats this with the real routers.

Target (docs/PROJECT_PLAN.md): Part A stages finish in < 10 s for a 10,000
intersection city with 500 orders and 20 vehicles.

Run:  python experiments/exp4_pipeline_timing.py
"""

import statistics

from common import COLORS, plt, save, style, write_csv
from planner.generator import generate_instance
from planner.pipeline import plan

CASES = [(30, 50, 3), (50, 200, 8), (70, 300, 12), (100, 500, 20)]   # grid, orders, vehicles
REPEATS = 3


def main():
    rows = []
    for grid, n, K in CASES:
        inst = generate_instance(grid=grid, n_orders=n, n_vehicles=K, capacity=100.0, seed=7)
        # time each case REPEATS times and keep the median of every stage,
        # so one slow run (background apps, CPU throttling) can't skew the result
        runs = [plan(inst) for _ in range(REPEATS)]
        p = runs[0]
        s = p.summary()
        T = {k: statistics.median(r.timings[k] for r in runs) for k in p.timings}
        rows.append({"V": inst.graph.n, "E": inst.graph.m, "orders": n, "vehicles": K,
                     "demand_kg": round(inst.total_demand), "fleet_kg": round(inst.fleet_capacity),
                     "served": s["orders_served"], "rejected": s["orders_rejected"],
                     "critical_rejected": s["critical_rejected"],
                     "reachability_s": round(T["reachability"], 4),
                     "admission_s": round(T["admission"], 4), "matrix_s": round(T["distance_matrix"], 4),
                     "assignment_s": round(T["assignment"], 4),
                     "partA_total_s": round(T["reachability"] + T["admission"]
                                            + T["distance_matrix"] + T["assignment"], 4)})
        print("  ", rows[-1])
    write_csv("A4_pipeline_timing.csv", rows)

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    labels = [f"V={r['V']}\nn={r['orders']}" for r in rows]
    bottom = [0.0] * len(rows)
    for c, (key, name) in enumerate([("matrix_s", "distance matrix (parallel Dijkstra)"),
                                     ("assignment_s", "assignment (sweep + relocate)"),
                                     ("admission_s", "admission (knapsack DP)"),
                                     ("reachability_s", "reachability check")]):
        vals = [r[key] for r in rows]
        ax.bar(labels, vals, bottom=bottom, color=COLORS[c], label=name, width=0.55,
               edgecolor="white", linewidth=2)
        bottom = [b + v for b, v in zip(bottom, vals)]
    for x, b in enumerate(bottom):
        ax.annotate(f"{b:.2f}s", (x, b), textcoords="offset points", xytext=(0, 4), ha="center",
                    fontsize=8, color="#191919")
    ax.axhline(10.0, color="#666666", linestyle="--", linewidth=1.2)
    ax.annotate("target 10 s", (len(rows) - 1, 10.0), textcoords="offset points", xytext=(0, 4),
                ha="center", fontsize=8, color="#666666")
    style(ax, f"Part A run time per stage, median of {REPEATS} runs", "instance", "seconds")
    ax.legend(frameon=False, fontsize=8, loc="center left")
    save(fig, "A4_pipeline_timing.png")


if __name__ == "__main__":
    main()

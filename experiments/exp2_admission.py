"""
Experiment A2 - order admission on overloaded days.

Q1: how much priority value does greedy lose vs the exact knapsack DP?
Q2: how do their running times scale with n (orders) and W (capacity units)?
Q3: is the DP really optimal? (checked against brute force for n <= 18)

Run:  python experiments/exp2_admission.py
"""

import statistics

from common import COLORS, MARKERS, plt, save, style, timeit, write_csv
from planner import admission as adm
from planner.generator import generate_city, generate_orders

SEEDS = range(5)
OVERLOAD = 1.3            # demand = 1.3 x capacity


def part1():
    g = generate_city(30, 30, seed=0)
    rows = []
    for n in [18, 50, 100, 200, 500, 1000, 2000]:
        for seed in SEEDS:
            orders = generate_orders(g, 0, n, seed=seed)
            cap = sum(o.weight for o in orders) / OVERLOAD
            t_dp, (a_dp, _) = timeit(adm.knapsack_dp, orders, cap, repeat=3)
            t_gr, (a_gr, _) = timeit(adm.greedy_density, orders, cap, repeat=3)
            row = {"n": n, "seed": seed, "W_units": int(cap / adm.UNIT_KG),
                   "dp_value": adm.total_value(a_dp), "greedy_value": adm.total_value(a_gr),
                   "dp_s": round(t_dp, 5), "greedy_s": round(t_gr, 5), "brute_value": "", "brute_s": ""}
            if n <= 18:
                t_bf, (a_bf, _) = timeit(adm.brute_force, orders, cap, repeat=1)
                row["brute_value"] = adm.total_value(a_bf)
                row["brute_s"] = round(t_bf, 4)
                assert row["brute_value"] == row["dp_value"]
            rows.append(row)
        sub = [r for r in rows if r["n"] == n]
        gap = statistics.mean(1 - r["greedy_value"] / r["dp_value"] for r in sub) * 100
        print(f"  n={n:5d}  DP {statistics.median(r['dp_s'] for r in sub):.4f}s  "
              f"greedy {statistics.median(r['greedy_s'] for r in sub):.5f}s  greedy loses {gap:.2f}% value")
    write_csv("A2_admission.csv", rows)

    ns = sorted({r["n"] for r in rows})
    agg = lambda key: [statistics.median(r[key] for r in rows if r["n"] == n) for n in ns]
    gaps = [statistics.mean(100 * (1 - r["greedy_value"] / r["dp_value"]) for r in rows if r["n"] == n) for n in ns]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ax.plot(ns, agg("dp_s"), marker=MARKERS[0], color=COLORS[0], lw=2, ms=7, label="knapsack DP (chosen)")
    ax.plot(ns, agg("greedy_s"), marker=MARKERS[1], color=COLORS[1], lw=2, ms=7, label="greedy value/kg")
    ax.set_xscale("log"); ax.set_yscale("log")
    style(ax, "Admission run time (demand = 1.3 × capacity)", "orders n (log)", "seconds (log)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "A2_admission_time.png")



def part2():
    """DP time vs capacity W at fixed n - shows the pseudo-polynomial O(nW)."""
    g = generate_city(30, 30, seed=0)
    orders = generate_orders(g, 0, 500, seed=1)
    demand = sum(o.weight for o in orders)
    rows = []
    for frac in [0.1, 0.2, 0.4, 0.6, 0.77]:
        cap = demand * frac
        t, _ = timeit(adm.knapsack_dp, orders, cap, repeat=3)
        rows.append({"n": 500, "capacity_kg": round(cap), "W_units": int(cap / adm.UNIT_KG), "dp_s": round(t, 5)})
        print(f"  W={rows[-1]['W_units']:5d}  DP {t:.4f}s")
    write_csv("A2_admission_vs_W.csv", rows)


def part3():
    """Greedy's loss vs how overloaded the day is (30 instances per level)."""
    g = generate_city(30, 30, seed=0)
    rows = []
    for ov in [1.1, 1.3, 1.6, 2.0, 3.0, 5.0]:
        gaps = []
        for n in [50, 200, 500]:
            for seed in range(10):
                orders = generate_orders(g, 0, n, seed=seed)
                cap = sum(o.weight for o in orders) / ov
                v_dp = adm.total_value(adm.knapsack_dp(orders, cap)[0])
                v_gr = adm.total_value(adm.greedy_density(orders, cap)[0])
                gaps.append(100 * (1 - v_gr / v_dp))
        rows.append({"overload": ov, "instances": len(gaps), "mean_gap_pct": round(statistics.mean(gaps), 4),
                     "worst_gap_pct": round(max(gaps), 3), "instances_with_gap": sum(x > 0 for x in gaps)})
        print(f"  overload {ov}: mean loss {rows[-1]['mean_gap_pct']}%, worst {rows[-1]['worst_gap_pct']}%, "
              f"{rows[-1]['instances_with_gap']}/30 instances sub-optimal")
    write_csv("A2_greedy_gap_vs_overload.csv", rows)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    xs = [r["overload"] for r in rows]
    ax.plot(xs, [r["mean_gap_pct"] for r in rows], marker=MARKERS[0], color=COLORS[0], lw=2, ms=7, label="mean loss")
    ax.plot(xs, [r["worst_gap_pct"] for r in rows], marker=MARKERS[1], color=COLORS[1], lw=2, ms=7, label="worst loss")
    ax.set_ylim(bottom=0)
    style(ax, "Priority value greedy loses vs optimal DP", "demand / capacity", "value lost (%)")
    ax.legend(frameon=False, fontsize=8)
    save(fig, "A2_admission_gap.png")

    # adversarial instance: greedy picks the dense small item and blocks the big valuable one
    from planner.models import Order
    bad = [Order(0, 1, 1.0, 0, 100, 2, 1), Order(1, 1, 10.0, 0, 100, 2, 2), Order(2, 1, 10.0, 0, 100, 2, 2)]
    cap = 20.0
    v_dp = adm.total_value(adm.knapsack_dp(bad, cap)[0])
    v_gr = adm.total_value(adm.greedy_density(bad, cap)[0])
    print(f"  adversarial case: DP value {v_dp}, greedy value {v_gr}")


if __name__ == "__main__":
    print("A2 part 1")
    part1()
    print("A2 part 2")
    part2()
    print("A2 part 3")
    part3()

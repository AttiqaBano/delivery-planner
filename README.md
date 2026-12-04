# Smart Last-Mile Delivery Planner

**DAA semester project (BSDS-7, NUST SEECS)**

A courier company has one depot, K vans with a weight limit and a few hundred orders, each with a location, weight, time window and priority. The planner decides:

1. **which orders to accept** on an overloaded day (0/1 knapsack, dynamic programming);
2. **real travel times** between all stops over a city road network (Dijkstra);
3. **which van takes which order** (sweep clustering, balanced for drivers);
4. **the visiting order of each van** (TSP with time windows: Held-Karp DP + 2-opt/Or-opt heuristics).

The overall problem is the Capacitated Vehicle Routing Problem with Time Windows, which is NP-hard. The full plan, with the problem definition, the six complex-engineering criteria, the work split and the timeline, is in **[`docs/PROJECT_PLAN.md`](docs/PROJECT_PLAN.md)**.

---

## Project status

| Part | Owner | What | Status |
|---|---|---|---|
| Problem definition + formal model | Member A | `docs/PROJECT_PLAN.md`, `docs/REPORT_PART_A.md` §1–2 | ✅ done |
| M1 Data generator | Member A | `planner/generator.py` | ✅ done |
| M2 Shortest paths + distance matrix | Member A | `planner/shortest_paths.py` | ✅ done |
| M3a Order admission (knapsack) | Member A | `planner/admission.py` | ✅ done |
| M3b Order → van assignment | Member A | `planner/assignment.py` | ✅ done |
| Shared: data model, schedule simulator, pipeline, CLI | Member A | `planner/models.py`, `schedule.py`, `pipeline.py`, `main.py` | ✅ done |
| Part A tests (69) + experiments A1–A4 | Member A | `tests/`, `experiments/exp1–4`, `results/A*` | ✅ done |
| Part A report sections + slides | Member A | `docs/REPORT_PART_A.md`, `docs/SLIDES_PART_A.md` | ✅ drafted |
| M4 Routing per van (Held-Karp, NN, 2-opt, Or-opt, auto) | Member B | `planner/routing/tsp.py` | ⏳ to do (stubs ready) |
| M5 Stakeholder objective | Member B | `planner/routing/objective.py` | ⏳ to do (stubs ready) |
| Route maps on real roads | Member B | `planner/visualize.py::plot_routes` | ⏳ to do |
| Part B tests + experiments B1–B4 | Member B | `tests/test_part_b.py`, `experiments/` | ⏳ to do |
| Part B report, final report merge, slides, LMS zip | Member B | `docs/` | ⏳ to do |

### What Member A built (Part A)

- **Data generator.** A realistic synthetic city: a jittered grid with arterial roads and central congestion, kept connected by a union-find spanning tree. Orders are clustered, with log-normal weights, priority classes and time windows. Instances save and load as JSON.
- **Shortest paths.**
  - Dijkstra (binary heap, lazy deletion, early stop) is the chosen method.
  - Bellman-Ford, Floyd-Warshall and A* are implemented and benchmarked as alternatives.
  - Builds the k × k travel-time matrix with real-path reconstruction.
- **Admission.** Exact 0/1 knapsack DP (critical orders are must-serve), greedy value/kg, and brute force for validation.
- **Assignment.** Balanced sweep (cuts at each van's fair share of weight) followed by a relocate local search (chosen); also classic sweep, k-center nearest-seed and first-fit decreasing; MST-based route-cost proxy (MST ≤ TSP ≤ 2·MST).
- **Robustness.** Input validation with clear errors, unreachable customers rejected instead of breaking the plan, a reason for every rejected order, parallel distance matrix on all CPU cores, plan export to JSON.
- **Pipeline and CLI.** These run the whole system end to end today, using two placeholder routers.

**Key results** (details in `docs/REPORT_PART_A.md`):
- Dijkstra is 10×+ faster than the alternatives. Floyd-Warshall takes 100 s at 2,500 nodes.
- The knapsack DP is exact and takes about 0.1 s for 2,000 orders. Greedy can lose 33% on adversarial input.
- Sweep gives 13–29% shorter routes than k-center seeding and 1.6–2.5× shorter than FFD. Balanced sweep + relocate keeps total route length on par with classic sweep, makes the longest route 3–5% shorter, and cuts load imbalance from 29–44 kg to about 7 kg.
- Part A on a 10,000-intersection city with 500 orders: about 9 s single-core on our laptop. The distance matrix goes parallel only for very large cities (on Windows, starting processes is slow enough to make medium cases slower). `experiments/bench_workers.py` finds the best `--workers` value for your machine.

### What Member B will build (Part B)

Read `docs/PROJECT_PLAN.md` §5–6 first. Every function to write already exists as a stub with a docstring:

1. `planner/routing/tsp.py`: `nearest_neighbour`, `two_opt`, `or_opt`, `nn_two_opt`, `nn_two_opt_or_opt`, `held_karp`, `auto`.
2. `planner/routing/objective.py`: `route_cost` with the stakeholder profiles.
3. Register the new routers in `planner/routing/__init__.py` (`ROUTERS`). They then appear automatically in `--router`.
4. `planner/visualize.py::plot_routes`: draw routes along real roads with `plan.dm.path(i, j)`.
5. Experiments:
   - B1: heuristic optimality gap vs Held-Karp.
   - B2: routing time vs stops.
   - B3: stakeholder profiles trade-off.
   - B4: full system vs the baseline routers.
6. Report Part B, merge both parts, slides 8–14, and the final zip.

**Interface:** order `i` is matrix row `i + 1` (row 0 = depot). `dm.t(i, j)` gives travel minutes. `simulate_route(route, orders, dm, vehicle)` gives travel, lateness, overtime and arrival times.

---

## How to run

Requires Python 3.9+.

```bash
pip install -r requirements.txt

# 1. full demo: generate a city + orders and plan the day (prints a JSON summary)
python main.py demo --grid 50 --orders 200 --vehicles 8 --capacity 100 --plot results/demo_assignment.png

# 2. or generate once, then plan with different methods
python main.py generate --grid 50 --orders 200 --vehicles 8 --capacity 100 --out data/city50_200.json
python main.py plan --instance data/city50_200.json --assign sweep --admission dp --router by_ready --save results/plan.json
python main.py plan --instance data/city50_200.json --assign ffd            # compare an alternative

# 3. tests
python -m pytest -q

# 4. reproduce every Part A experiment (~2 min; CSV + PNG into results/)
python experiments/run_all_part_a.py

# 5. find the best number of CPU processes for the distance matrix on this computer
python experiments/bench_workers.py
```

**CLI options**

| Option | Values |
|---|---|
| `--admission` | `dp` · `greedy` · `all` |
| `--sp` | `dijkstra` · `dijkstra_full` · `bellman_ford` · `floyd_warshall` · `astar` |
| `--assign` | `sweep` (balanced + relocate) · `sweep_basic` · `sweep_unbalanced` · `nearest_seed` · `ffd` |
| `--router` | `by_ready` · `as_assigned` (baselines), plus Member B's routers once they are registered |
| `--workers` | CPU processes for the distance matrix (default automatic; `1` = no parallelism) |
| `--tol` | fairness band for van loads in the relocate step (default `0.10` = ±10%) |
| `--save` | write the full plan (routes, arrival times, rejected orders with reasons) to a JSON file |

## Repository layout

```
main.py                      CLI (generate / plan / demo)
planner/
  models.py                  Graph, Order, Vehicle, Instance (+ JSON I/O)          [A]
  generator.py               synthetic city + orders                                [A]
  shortest_paths.py          Dijkstra, Bellman-Ford, Floyd-Warshall, A*, matrix     [A]
  admission.py               knapsack DP, greedy, brute force                       [A]
  assignment.py              sweep, nearest-seed, FFD, MST proxy                    [A]
  schedule.py                simulate a route -> arrival times, lateness, overtime  [A]
  pipeline.py                admission -> matrix -> assignment -> routing -> plan   [A]
  visualize.py               cluster map [A], route map [B]
  routing/
    __init__.py              router registry + baseline routers                     [A]
    tsp.py                   Held-Karp, NN, 2-opt, Or-opt, auto                     [B]
    objective.py             stakeholder cost profiles                              [B]
tests/test_part_a.py         69 tests for Part A                                    [A]
experiments/exp1-4_*.py      Part A experiments                                     [A]
experiments/bench_workers.py best --workers value for this computer               [A]
results/                     CSV + PNG outputs of the experiments
```

## Contribution summary

- **Member A:** problem definition and model, modules M1–M3, shared pipeline/CLI/simulator, Part A tests, experiments A1–A4, Part A report and slides.
- **Member B:** modules M4–M5, route visualisation, Part B tests, experiments B1–B4, Part B report, final report assembly, slides 8–14, submission.
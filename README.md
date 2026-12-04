# Smart Last-Mile Delivery Planner

**CS-251 Design and Analysis of Algorithms**

**School of Electrical Engineering and Computer Science (SEECS), NUST**

---

## 1. Overview

A courier company runs one depot and a small fleet of vans, each with a weight limit. On a typical day it receives a few hundred parcel orders. Every order has a delivery location somewhere in the city, a weight, a time window in which the customer expects it, and a priority: standard, express, or critical (for example, medicine).

This project plans that delivery day. Given the city road network, the orders and the fleet, the planner decides:

1. **Which orders to accept.** On busy days the vans cannot carry everything, so the most valuable orders that fit are chosen. Critical orders always come first.
2. **How long it takes to drive between any two stops,** using shortest paths on the road network.
3. **Which van serves which order,** keeping routes short and the workload fair between drivers.
4. **The order in which each van visits its customers,** so that it drives as little as possible and arrives within the time windows.

Taken together this is the Capacitated Vehicle Routing Problem with Time Windows (CVRPTW). It is NP-hard, so no known algorithm solves large instances exactly in reasonable time. The project therefore splits the problem into stages and uses an exact method where a stage is small enough, and a well-justified heuristic where it is not. Every stage is compared against at least two alternatives.

The work is divided between two members. **Part A** (stages 1 to 3, plus the shared framework) is complete. **Part B** (stage 4, the stakeholder objective and the end-to-end evaluation) is described in detail in section 6 of this file.

---

## 2. Problem definition

**Inputs**

- A road network `G = (V, E)`, undirected, where each road has a travel time in minutes and a length in kilometres. Test cities range from 400 to 10,000 intersections.
- A depot node `d`.
- Orders `o_1 ... o_n`, each with a node, a weight in kg, a time window `[ready, due]` in minutes from the start of the shift, a service time in minutes, and a priority of 1, 2 or 3.
- `K` vehicles, each with a capacity in kg and a shift length (480 minutes by default).

**Outputs**

- The accepted orders, and the rejected orders with a reason for each.
- For every van, an ordered route that starts and ends at the depot, with arrival times.
- Summary metrics: total travel time, lateness, number of late deliveries, overtime, load balance and running time per stage.

**Constraints**

- Hard: a van never carries more than its capacity, and every accepted order is delivered exactly once.
- Soft: time windows and shift length. Arriving late or finishing after the shift is allowed, but it is penalised.

**Stakeholders and why their goals conflict**

| Stakeholder | Wants | Conflicts with |
|---|---|---|
| Company | Low total travel time and fuel cost | Customers, because meeting time windows forces detours |
| Customers | On-time delivery, priority respected | Company, for the same reason |
| Drivers | Similar workloads and no overtime | Company, because perfectly balanced vans give slightly longer routes |

**Units used everywhere in the code:** distance in km, time in minutes from shift start, weight in kg.

---

## 3. How the system works

The planner is a pipeline. Each stage feeds the next.

```
Instance (city, orders, fleet)
   |
   |  0. Validate input, one Dijkstra run from the depot to find unreachable customers
   |  1. Admission         0/1 knapsack DP                  which orders to accept        [Part A]
   |  2. Distance matrix   Dijkstra from every stop        travel time between all stops  [Part A]
   |  3. Assignment        balanced sweep + relocate        which van takes which order   [Part A]
   |  4. Routing           Held-Karp / NN + 2-opt + Or-opt  visiting order for each van    [Part B]
   v  5. Schedule simulation and metrics                    the final plan
```

| Stage | Chosen method | Alternatives implemented and compared |
|---|---|---|
| Shortest paths | Dijkstra with a binary heap, run once per stop, parallel on large cities | Floyd-Warshall, Bellman-Ford, A* per pair |
| Admission | Exact 0/1 knapsack DP, critical orders must be served, ties broken in favour of nearer orders | Greedy by value per kg, brute force (for validation) |
| Assignment | Sweep cut at each van's fair share of weight, then a relocate local search | Classic sweep, k-center nearest seed, first-fit decreasing |
| Routing (Part B) | Held-Karp for small routes, nearest neighbour + 2-opt + Or-opt otherwise | Baseline routers, each heuristic on its own |

---

## 4. Part A: what has been built

**Data generator** (`planner/generator.py`). Real courier data is private, so the project generates cities and orders that look like real ones. The city is a jittered grid of intersections about 250 m apart. Every fifth road is a fast arterial road and the rest are slower local streets. Travel is slower near the city centre to model congestion, and some street segments are removed to create dead ends. A random spanning tree built with union-find is always kept, so the city stays connected. Customers cluster around a few residential hotspots, parcel weights follow a log-normal distribution, and time windows get narrower as priority increases.

**Shortest paths** (`planner/shortest_paths.py`). Dijkstra with a binary heap and lazy deletion, stopping early once every stop has been reached. Floyd-Warshall, Bellman-Ford and A* are implemented for comparison. The module builds the full travel-time matrix between the depot and all customers, and can reconstruct the actual road path between any two stops. On large cities the independent Dijkstra runs are spread across CPU cores.

**Admission** (`planner/admission.py`). Choosing which orders to accept under a capacity limit is the 0/1 knapsack problem. It is solved exactly with dynamic programming in O(nW) time. Critical orders are accepted first. When two choices have the same value, the one closer to the depot wins. A greedy method and a brute-force checker are included for comparison and testing.

**Assignment** (`planner/assignment.py`). Customers are sorted by their angle around the depot and cut into slices, so that each van receives its fair share of the total weight. A relocate local search then moves individual orders to a neighbouring van whenever that shortens the routes without breaking the fairness band. Route quality is estimated with the minimum spanning tree of each van's stops, which is backed by the bound MST <= optimal tour <= 2 x MST.

**Shared framework.** The data model (`models.py`), the schedule simulator (`schedule.py`), the pipeline (`pipeline.py`), the command-line tool (`main.py`) and plotting of van assignments (`visualize.py`). Input is validated with clear error messages, unreachable customers are rejected rather than breaking the plan, and every rejected order is given a reason. A complete plan can be saved as JSON.

**Tests and experiments.** 69 unit tests in `tests/test_part_a.py`. Four experiments in `experiments/` produce the CSV files and charts in `results/`.

**Main results** (measured on our laptop)

- Dijkstra is at least ten times faster than every alternative. At 2,500 intersections, Floyd-Warshall takes about 88 seconds and needs a matrix of every pair of intersections. Dijkstra takes 0.16 seconds.
- The knapsack DP is provably optimal and still takes under 0.1 seconds for 2,000 orders. Greedy is usually close on our data, but it loses a third of the value on a small adversarial example.
- Measured by the MST route estimate, sweep gives routes 16 to 31 percent shorter than k-center seeding, and 1.6 to 2.6 times shorter than first-fit decreasing. Compared with the classic sweep that fills each van to capacity, the chosen version keeps the estimated total route length within about 4 percent, makes the longest route 7 to 15 percent shorter, and reduces the spread of van loads (standard deviation) from 29 to 44 kg to under 7 kg.
- For a 10,000-intersection city with 500 orders and 20 vans, all of Part A runs in about 2.7 seconds.

---

## 5. Getting started

Python 3.9 or newer is required.

```bash
python -m venv venv
venv\Scripts\activate            # Windows. On macOS/Linux: source venv/bin/activate
pip install -r requirements.txt

python -m pytest -q              # should report 69 passed
python main.py demo --capacity 100 --save results/plan.json
```

The demo generates a city of 2,500 intersections with 200 orders, plans the day and prints a summary. `results/plan.json` contains each van's stops with arrival times, and every rejected order with its reason.

**Other useful commands**

```bash
# Save an instance once, then plan it with different methods
python main.py generate --grid 50 --orders 200 --vehicles 8 --capacity 100 --out data/city.json
python main.py plan --instance data/city.json --assign sweep
python main.py plan --instance data/city.json --assign ffd
python main.py plan --instance data/city.json --plot results/assignment.png

# Reproduce all Part A experiments (a few minutes; writes CSV and PNG files to results/)
python experiments/run_all_part_a.py

# Find the best number of CPU processes for the distance matrix on this computer
python experiments/bench_workers.py
```

**Command-line options**

| Option | Values |
|---|---|
| `--admission` | `dp` (default), `greedy`, `all` |
| `--sp` | `dijkstra` (default), `dijkstra_full`, `bellman_ford`, `floyd_warshall`, `astar` |
| `--assign` | `sweep` (default), `sweep_basic`, `sweep_unbalanced`, `nearest_seed`, `ffd` |
| `--router` | `by_ready` (default), `as_assigned`, plus Part B routers once registered |
| `--workers` | CPU processes for the distance matrix. Automatic by default, `1` disables parallelism |
| `--tol` | Fairness band for van loads during relocate. Default `0.10`, meaning plus or minus 10 percent |
| `--plot` | Save a map of the van assignment as a PNG |
| `--save` | Save the full plan as JSON |

---

## 6. Part B: what remains to be built

Part B covers the last stage of the pipeline: deciding the order in which each van visits its customers, scoring routes from the point of view of each stakeholder, and evaluating the complete system. Every function that needs to be written already exists as a stub with a docstring, and the pipeline already calls into it. Nothing in Part A needs to change. If a change to a Part A file does seem necessary, please discuss it first so that the existing tests keep passing.

### 6.1 What Part A provides

All of these are ready to use.

**Index convention.** This is the one rule to keep in mind throughout. The orders assigned to the vans are stored in a list called `orders`. Order `i` in that list corresponds to **row `i + 1`** of the distance matrix. **Row 0 is always the depot.**

**Distance matrix** (`dm`, a `DistanceMatrix` object)

```python
dm.t(i, j)        # travel time in minutes between matrix rows i and j
dm.D              # the full matrix as a numpy array
dm.path(i, j)     # list of road-network nodes on the shortest path between rows i and j
                  # (only available when the plan was built with keep_paths=True)
```

**Order** fields: `id`, `node`, `weight` (kg), `ready` and `due` (minutes), `service` (minutes), `priority` (1, 2 or 3), and `value` (1, 3 or 8, derived from priority).

**Vehicle** fields: `id`, `capacity` (kg), `shift_end` (minutes, 480 by default).

**Schedule simulator** (`planner/schedule.py`)

```python
from planner.schedule import simulate_route

s = simulate_route(route, orders, dm, vehicle)
# route is a list of order indices in visiting order, for example [4, 0, 7]
# s["travel_min"]    total driving time, including the return to the depot
# s["lateness_min"]  total minutes late, summed over all stops
# s["late_count"]    number of late deliveries
# s["wait_min"]      time spent waiting when arriving before a window opens
# s["finish_min"]    time the van is back at the depot
# s["overtime_min"]  minutes past the end of the shift
# s["arrivals"]      arrival time at each stop
# s["load_kg"]       total weight carried
```

Arriving before `ready` makes the driver wait. Arriving after `due` is allowed but counts as lateness.

### 6.2 The routing interface

Every router has the same signature:

```python
def router(group, orders, dm, vehicle) -> list:
    ...
```

`group` is the list of order indices assigned to one van. The function must return the same indices in the order the van should visit them. Returning a list that is not a permutation of `group` raises an error in `solve_route`, so mistakes show up immediately.

### 6.3 Tasks

**Task 1. Routing algorithms** in `planner/routing/tsp.py`

| Function | What it should do |
|---|---|
| `nearest_neighbour(group, orders, dm, vehicle)` | Greedy construction. Start at the depot and repeatedly go to the closest stop that has not been visited yet. O(m^2) for m stops. |
| `two_opt(route, orders, dm, vehicle)` | Improve an existing route by reversing a segment whenever that lowers the cost. Repeat until no reversal helps. Note that it takes a **route**, not a group. |
| `or_opt(route, orders, dm, vehicle)` | Improve an existing route by moving a chain of one to three consecutive stops to a better position. This is often what fixes time-window violations that 2-opt cannot. |
| `nn_two_opt(group, ...)` | Nearest neighbour followed by 2-opt. |
| `nn_two_opt_or_opt(group, ...)` | Nearest neighbour, then 2-opt, then Or-opt. |
| `held_karp(group, orders, dm, vehicle)` | Exact dynamic programming over subsets: `dp[S][j]` is the cheapest way to leave the depot, visit every stop in set S and end at stop j. O(2^m x m^2) time and O(2^m x m) memory, so it is only practical up to about 12 stops. |
| `auto(group, orders, dm, vehicle)` | Use `held_karp` when the van has at most a threshold number of stops (around 10 to 12), otherwise `nn_two_opt_or_opt`. This is the method the final system should use. |

A route's cost should come from `route_cost` (Task 2) rather than from travel time alone, so that time windows influence the improvement steps. It is worth comparing both versions in the experiments.

**Task 2. Stakeholder objective** in `planner/routing/objective.py`

Implement `route_cost(route, orders, dm, vehicle, profile)`. It should call `simulate_route` and combine the results into one number:

```
cost = a x travel_min  +  b x (lateness weighted by order priority)  +  c x overtime_min
```

The weights come from the `PROFILES` dictionary already in the file: `balanced`, `company`, `customer` and `driver`. The starting values there are suggestions. Tune them, and be ready to justify the final choice. The point of the profiles is to show how the plan changes depending on whose interests come first.

**Task 3. Register the routers** in `planner/routing/__init__.py`

The `ROUTERS` dictionary already contains the entries as comments. Uncomment each one once its function works. Registered routers automatically become available on the command line:

```bash
python main.py demo --capacity 100 --router auto
```

**Task 4. Route maps** in `planner/visualize.py`

Implement `plot_routes(inst, plan, path)`. Draw each van's route along the real roads with `plan.dm.path(i, j)`, one colour per van, and mark the depot. The plan has to be built with `keep_paths=True` for paths to be available, so a command-line flag such as `--plot-routes` will need to pass that through to `plan()` in `main.py`.

**Task 5. Tests** in a new file `tests/test_part_b.py`

At a minimum, check that:

- every router returns a permutation of its group, including for groups of size 0, 1 and 2;
- `held_karp` matches a brute-force search over all orderings on small groups of up to 7 or 8 stops;
- `two_opt` and `or_opt` never make a route worse than the one they were given;
- `auto` switches methods at the chosen threshold;
- `route_cost` responds to the profile weights as expected.

Look at `tests/test_part_a.py` for the style and the fixtures used there.

**Task 6. Experiments** in `experiments/`, named `exp5_...py` onwards

| Experiment | Question it answers |
|---|---|
| B1 | How far from optimal are the heuristics? Compare each heuristic against Held-Karp on many small routes and report the average and worst gap. |
| B2 | How does running time grow with the number of stops for each method? Where does Held-Karp stop being practical? |
| B3 | How do the stakeholder profiles change the plan? Compare total travel, lateness, late deliveries and overtime under each profile. |
| B4 | How does the complete system compare with the baseline routers (`by_ready`, `as_assigned`) on the same days, across several city sizes? |

`experiments/common.py` already has helpers for timing (`timeit`), writing CSV files (`write_csv`), consistent chart styling (`style`, `COLORS`, `MARKERS`) and saving figures (`save`). Using them keeps the charts consistent with Part A. Please write results to `results/` as `B1_...csv` and `B1_...png`, and so on, and add a `run_all_part_b.py` like the Part A one.

### 6.4 Targets

| Target | Value |
|---|---|
| Held-Karp | Routes of up to 12 stops in under 2 seconds each |
| Heuristic quality | Within about 5 percent of Held-Karp on routes small enough to check |
| Full plan, typical day (2,500 intersections, 200 orders, 8 vans) | Under 10 seconds including routing |
| Critical orders rejected | None, whenever they fit |

### 6.5 Suggested order of work

1. Run the demo and the tests, and read `planner/pipeline.py` to see how the stages connect.
2. Write `nearest_neighbour` and register it. The pipeline then produces real routes straight away.
3. Write `route_cost`, then `two_opt` and `or_opt` on top of it.
4. Write `held_karp` and test it against brute force.
5. Write `auto`, then the tests, the route map and the experiments.

### 6.6 Working with the repository

```bash
git clone https://github.com/AttiqaBano/delivery-planner.git
cd delivery-planner
# set up the environment as in section 5

# after making changes
git add .
git commit -m "Short description of the change"
git pull
git push
```

Run `git pull` before every `git push`, in case the other member has pushed something in the meantime. Commit from your own GitHub account, so that the history shows who wrote what. This is also what the individual contribution statement in the report will rely on.

---

## 7. Repository layout

```
main.py                        command-line tool (generate, plan, demo)
planner/
  models.py                    Graph, Order, Vehicle, Instance, input validation      Part A
  generator.py                 synthetic city and order generator                     Part A
  shortest_paths.py            Dijkstra, Bellman-Ford, Floyd-Warshall, A*, matrix     Part A
  admission.py                 knapsack DP, greedy, brute force                       Part A
  assignment.py                sweep, relocate, nearest seed, FFD, MST estimate       Part A
  schedule.py                  route simulation: arrivals, lateness, overtime         Part A
  pipeline.py                  runs all stages and builds the plan                    Part A
  visualize.py                 assignment map (Part A), route map (Part B)
  routing/
    __init__.py                router registry and baseline routers                   Part A
    tsp.py                     Held-Karp, nearest neighbour, 2-opt, Or-opt, auto      Part B
    objective.py               stakeholder cost profiles                              Part B
tests/
  test_part_a.py               69 tests                                               Part A
  test_part_b.py               to be added                                            Part B
experiments/
  common.py                    shared helpers for timing, CSV output and charts
  exp1 ... exp4, run_all_part_a.py, bench_workers.py                                  Part A
  exp5 onwards, run_all_part_b.py                                                     Part B
results/                       CSV files and charts produced by the experiments
```

---

## 8. Status and contributions

| Component | Owner | Status |
|---|---|---|
| Problem definition (section 2) | Member A | Complete |
| Data generator | Member A | Complete |
| Shortest paths and distance matrix | Member A | Complete |
| Order admission | Member A | Complete |
| Order-to-van assignment | Member A | Complete |
| Data model, simulator, pipeline, command-line tool | Member A | Complete |
| Part A tests and experiments A1 to A4 | Member A | Complete |
| Routing per van | Member B | To do, stubs in place |
| Stakeholder objective | Member B | To do, stubs in place |
| Route maps | Member B | To do |
| Part B tests and experiments B1 to B4 | Member B | To do |

The written report and the presentation will be prepared together once both parts of the code are complete. The submission deadline is 22 December.
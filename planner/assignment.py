"""
Module 3b (Member A) - assign admitted orders to vehicles (clustering).

Splitting n orders into K capacity-limited groups is a bin-packing /
capacitated-clustering problem, both NP-hard.  The classic way to make the
whole Vehicle Routing Problem tractable is *cluster-first, route-second*
(Gillett & Miller 1974): first split orders into vehicles (this file),
then solve one small TSP per vehicle (Member B, planner/routing/).

Convention used by every function here
--------------------------------------
* `orders[i]` lives in row `i + 1` of the DistanceMatrix `dm` (row 0 = depot).
* Result: `groups[k]` = list of indices into `orders` for vehicle k, plus
  a list of indices that could not be placed anywhere.

Methods
-------
* sweep           - chosen design.  Sort customers by polar angle around the
                    depot, cut the circle into consecutive slices so every van
                    gets its fair share of weight (O(n log n)), then improve
                    with a relocate local search (relocate()).
* sweep_basic     - the same sweep without the local search (ablation).
* sweep_unbalanced- classic sweep, each van filled to capacity.
* nearest_seed    - alternative #1.  Greedy k-center seeds (farthest-point,
                    a 2-approximation for k-center) then put each order on the
                    nearest seed with room (largest orders first).  O(n K).
* ffd             - alternative #2.  First-Fit-Decreasing bin packing: best
                    possible packing (FFD <= 11/9 OPT + 6/9 bins) but ignores
                    geography completely.  O(n log n + n K).

Quality proxy (no routing needed): mst_cost.  For a metric (shortest-path
times obey the triangle inequality) the optimal tour T* of a cluster obeys
MST <= T* <= 2 * MST, so the MST weight of {depot} U cluster is a cheap,
theory-backed estimate of the route cost the cluster will produce.
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import numpy as np

from .models import Order, Vehicle
from .shortest_paths import DistanceMatrix

Groups = List[List[int]]


# ------------------------------------------------------------------ helpers
def _place_leftovers(left: List[int], orders, groups, loads, caps) -> List[int]:
    """Best-fit: put each leftover where it leaves the least spare room."""
    still = []
    for i in sorted(left, key=lambda i: -orders[i].weight):
        best, best_room = -1, math.inf
        for k in range(len(groups)):
            room = caps[k] - loads[k] - orders[i].weight
            if 0 <= room < best_room:
                best, best_room = k, room
        if best == -1:
            still.append(i)
        else:
            groups[best].append(i)
            loads[best] += orders[i].weight
    return still


def polar_angles(orders: Sequence[Order], coords, depot: int) -> List[float]:
    dx, dy = coords[depot]
    return [math.atan2(coords[o.node][1] - dy, coords[o.node][0] - dx) for o in orders]


# -------------------------------------------------------------------- sweep
def fair_shares(orders: Sequence[Order], vehicles: Sequence[Vehicle]) -> List[float]:
    """Each van's fair share of the total load, proportional to its capacity
    (so a 200 kg van gets twice the work of a 100 kg van in a mixed fleet)."""
    total = sum(o.weight for o in orders)
    C = sum(v.capacity for v in vehicles)
    return [total * v.capacity / C for v in vehicles]


def sweep(
    orders: Sequence[Order],
    vehicles: Sequence[Vehicle],
    coords,
    depot: int,
    balance: bool = True,
) -> Tuple[Groups, List[int]]:
    """Sweep algorithm.

    1. angle of every customer around the depot            O(n)
    2. sort by angle                                        O(n log n)
    3. start the sweep at the LARGEST angular gap, so no
       natural cluster is cut in half                       O(n)
    4. cut the sorted list into K consecutive slices:
       * balance=False (classic Gillett-Miller): fill each van to
         capacity, then move to the next one.
       * balance=True (chosen): cumulative cutting.  Van k's slice
         ends where the running total of weight crosses
             share_0 + ... + share_k    (fair shares, see fair_shares)
         An order goes to the van whose cut its weight-midpoint falls
         before.  Every van then ends within about one parcel of its
         fair share, instead of early vans grabbing too much.  O(n)
    5. leftovers -> best-fit into any vehicle with room
    """
    n, K = len(orders), len(vehicles)
    if n == 0:
        return [[] for _ in range(K)], []
    ang = polar_angles(orders, coords, depot)
    idx = sorted(range(n), key=lambda i: ang[i])
    # largest gap between consecutive angles (circularly)
    gaps = [(ang[idx[(j + 1) % n]] - ang[idx[j]]) % (2 * math.pi) for j in range(n)]
    start = (max(range(n), key=lambda j: gaps[j]) + 1) % n if n > 1 else 0
    idx = idx[start:] + idx[:start]

    caps = [v.capacity for v in vehicles]
    groups: Groups = [[] for _ in range(K)]
    loads = [0.0] * K
    left: List[int] = []

    if balance:
        cuts = np.cumsum(fair_shares(orders, vehicles))   # where each slice should end
        cum, k = 0.0, 0
        for i in idx:
            w = orders[i].weight
            while k < K - 1 and cum + w / 2 > cuts[k]:
                k += 1
            kk = k
            while kk < K and loads[kk] + w > caps[kk]:   # never break capacity
                kk += 1
            if kk == K:
                left.append(i)
            else:
                groups[kk].append(i)
                loads[kk] += w
            cum += w
    else:
        k = 0
        for i in idx:
            w = orders[i].weight
            while k < K and loads[k] + w > caps[k]:
                k += 1
            if k == K:
                left.append(i)
                continue
            groups[k].append(i)
            loads[k] += w
    return groups, _place_leftovers(left, orders, groups, loads, caps)


# ------------------------------------------------- improvement: relocate moves
def _mst_rows(rows: List[int], L: List[List[float]]) -> float:
    """Prim's algorithm, O(m^2), on plain Python lists.
    For the small clusters relocate() evaluates thousands of times (m ~ 10-40)
    this is several times faster than the numpy version: numpy's per-call
    overhead dominates when the arrays are tiny."""
    m = len(rows)
    if m <= 1:
        return 0.0
    INF = math.inf
    key = [INF] * m
    key[0] = 0.0
    used = [False] * m
    total = 0.0
    for _ in range(m):
        u, best = -1, INF
        for j in range(m):
            if not used[j] and key[j] < best:
                u, best = j, key[j]
        used[u] = True
        total += best
        Lu = L[rows[u]]
        for j in range(m):
            if not used[j]:
                d = Lu[rows[j]]
                if d < key[j]:
                    key[j] = d
    return total


def relocate(
    groups: Groups,
    orders: Sequence[Order],
    vehicles: Sequence[Vehicle],
    D: np.ndarray,
    tol: float = 0.10,
    candidates: int = 3,
    max_passes: int = 5,
    boundary: float = 1.5,
) -> Groups:
    """Local search that repairs greedy mistakes of the sweep.

    Move:     take one order out of van a and put it into van b.
    Accept:   only if total route-cost proxy (sum of MSTs) goes DOWN and
              both vans stay inside the fairness band
                  share_k * (1 - tol)  <=  load_k  <=  min(Q_k, share_k * (1 + tol))
              -> company (shorter routes) improves without hurting drivers.
    Pruning:  an order is only tried in van b if its nearest customer in b is
              at most `boundary` x its nearest customer in its own van.
              Orders deep inside their own cluster can't gain from moving,
              so ~80% of evaluations are skipped (measured: 3-6x faster,
              route-cost proxy within 0.5% of the unpruned search).
    Search:   at most `candidates` nearest such vans per order, best
              improvement; repeat until a pass makes no move or max_passes.
    Terminates: every accepted move strictly lowers a finite sum, and there
              are finitely many assignments; max_passes caps the run time.
    Cost per pass: O(n * (n + candidates * m^2)), m = stops per van.
    Groups are modified in place and also returned.
    """
    K = len(groups)
    if K < 2:
        return groups
    L = np.minimum(D, D.T).tolist()            # fast Python lookups, symmetric
    caps = [v.capacity for v in vehicles]
    share = fair_shares(orders, vehicles)
    lo = [s * (1 - tol) for s in share]
    hi = [min(c, s * (1 + tol)) for c, s in zip(caps, share)]
    loads = [sum(orders[i].weight for i in g) for g in groups]
    rows = [[i + 1 for i in g] for g in groups]          # matrix rows per van
    cost = [_mst_rows([0] + r, L) for r in rows]

    for _ in range(max_passes):
        moved = False
        for a in range(K):
            for i in list(groups[a]):
                w = orders[i].weight
                if loads[a] - w < lo[a]:
                    continue
                Li = L[i + 1]
                own = min((Li[r] for r in rows[a] if r != i + 1), default=Li[0])
                near = []
                for b in range(K):
                    if b == a or not rows[b] or loads[b] + w > hi[b] + 1e-9:
                        continue
                    db = min(Li[r] for r in rows[b])
                    if db <= boundary * own:
                        near.append((db, b))
                if not near:
                    continue
                near.sort()
                rest = [r for r in rows[a] if r != i + 1]
                cost_a = _mst_rows([0] + rest, L)
                best = None
                for _db, b in near[:candidates]:
                    cost_b = _mst_rows([0] + rows[b] + [i + 1], L)
                    delta = cost_a + cost_b - cost[a] - cost[b]
                    if delta < -1e-9 and (best is None or delta < best[0]):
                        best = (delta, b, cost_b)
                if best is not None:
                    _, b, cost_b = best
                    groups[a] = [j for j in groups[a] if j != i]
                    groups[b].append(i)
                    rows[a] = rest
                    rows[b] = rows[b] + [i + 1]
                    loads[a] -= w
                    loads[b] += w
                    cost[a], cost[b] = cost_a, cost_b
                    moved = True
        if not moved:
            break
    return groups
    caps = [v.capacity for v in vehicles]
    share = fair_shares(orders, vehicles)
    lo = [s * (1 - tol) for s in share]
    hi = [min(c, s * (1 + tol)) for c, s in zip(caps, share)]
    loads = [sum(orders[i].weight for i in g) for g in groups]
    cost = [mst_cost([0] + [i + 1 for i in g], D) for g in groups]

    for _ in range(max_passes):
        moved = False
        for a in range(K):
            for i in list(groups[a]):
                w = orders[i].weight
                if loads[a] - w < lo[a]:
                    continue
                # closest other vans that have room for this order
                cand = [b for b in range(K) if b != a and groups[b] and loads[b] + w <= hi[b] + 1e-9]
                if not cand:
                    continue
                cand.sort(key=lambda b: D[i + 1, [j + 1 for j in groups[b]]].min())
                rest = [j for j in groups[a] if j != i]
                cost_a = mst_cost([0] + [j + 1 for j in rest], D)
                best = None
                for b in cand[:candidates]:
                    cost_b = mst_cost([0] + [j + 1 for j in groups[b]] + [i + 1], D)
                    delta = cost_a + cost_b - cost[a] - cost[b]
                    if delta < -1e-9 and (best is None or delta < best[0]):
                        best = (delta, b, cost_b)
                if best is not None:
                    _, b, cost_b = best
                    groups[a] = rest
                    groups[b].append(i)
                    loads[a] -= w
                    loads[b] += w
                    cost[a], cost[b] = cost_a, cost_b
                    moved = True
        if not moved:
            break
    return groups


# ------------------------------------------------------------- nearest seed
def nearest_seed(
    orders: Sequence[Order],
    vehicles: Sequence[Vehicle],
    dm: DistanceMatrix,
) -> Tuple[Groups, List[int]]:
    n, K = len(orders), len(vehicles)
    if n == 0:
        return [[] for _ in range(K)], []
    D = dm.D
    rows = np.arange(1, n + 1)
    # farthest-point (Gonzalez) seeding, first seed = farthest from depot
    seeds = [int(rows[np.argmax(D[0, rows])])]
    mind = D[seeds[0], rows].copy()
    while len(seeds) < min(K, n):
        nxt = int(rows[np.argmax(mind)])
        seeds.append(nxt)
        mind = np.minimum(mind, D[nxt, rows])

    caps = [v.capacity for v in vehicles]
    groups: Groups = [[] for _ in range(K)]
    loads = [0.0] * K
    left = []
    for i in sorted(range(n), key=lambda i: -orders[i].weight):
        order_by_dist = sorted(range(len(seeds)), key=lambda s: D[seeds[s], i + 1])
        for s in order_by_dist:
            if loads[s] + orders[i].weight <= caps[s]:
                groups[s].append(i)
                loads[s] += orders[i].weight
                break
        else:
            left.append(i)
    return groups, _place_leftovers(left, orders, groups, loads, caps)


# ---------------------------------------------------------------------- FFD
def ffd(orders: Sequence[Order], vehicles: Sequence[Vehicle]) -> Tuple[Groups, List[int]]:
    K = len(vehicles)
    caps = [v.capacity for v in vehicles]
    groups: Groups = [[] for _ in range(K)]
    loads = [0.0] * K
    left = []
    for i in sorted(range(len(orders)), key=lambda i: -orders[i].weight):
        for k in range(K):
            if loads[k] + orders[i].weight <= caps[k]:
                groups[k].append(i)
                loads[k] += orders[i].weight
                break
        else:
            left.append(i)
    return groups, left


# ------------------------------------------------------------ quality proxy
def mst_cost(rows: Sequence[int], D: np.ndarray) -> float:
    """Prim's algorithm on the complete graph over `rows` (dense => O(m^2),
    which beats a heap-based Prim on dense graphs)."""
    rows = list(rows)
    m = len(rows)
    if m <= 1:
        return 0.0
    sub = D[np.ix_(rows, rows)]
    sub = np.minimum(sub, sub.T)          # symmetric safety
    in_tree = np.zeros(m, dtype=bool)
    key = np.full(m, np.inf)
    key[0] = 0.0
    total = 0.0
    for _ in range(m):
        u = int(np.argmin(np.where(in_tree, np.inf, key)))
        in_tree[u] = True
        total += key[u]
        key = np.where(in_tree, key, np.minimum(key, sub[u]))
    return float(total)


def assignment_stats(groups: Groups, orders: Sequence[Order], vehicles, D: np.ndarray) -> dict:
    loads = [sum(orders[i].weight for i in g) for g in groups]
    msts = [mst_cost([0] + [i + 1 for i in g], D) if g else 0.0 for g in groups]
    return {
        "loads": loads,
        "load_std": float(np.std(loads)),
        "max_load_util": max(l / v.capacity for l, v in zip(loads, vehicles)),
        "mst_per_vehicle": msts,
        "mst_total": float(sum(msts)),
        "mst_max": float(max(msts)),
        "stops_per_vehicle": [len(g) for g in groups],
    }


def assign(method: str, orders, vehicles, dm: DistanceMatrix, coords, depot: int, tol: float = 0.10):
    """Dispatch.  'sweep' (chosen) = balanced sweep + relocate local search."""
    if method == "sweep":
        groups, left = sweep(orders, vehicles, coords, depot, balance=True)
        return relocate(groups, orders, vehicles, dm.D, tol=tol), left
    if method == "sweep_basic":
        return sweep(orders, vehicles, coords, depot, balance=True)
    if method == "sweep_unbalanced":
        return sweep(orders, vehicles, coords, depot, balance=False)
    if method == "nearest_seed":
        return nearest_seed(orders, vehicles, dm)
    if method == "ffd":
        return ffd(orders, vehicles)
    raise ValueError(f"unknown assignment method {method!r}")


METHODS = ["sweep", "sweep_basic", "sweep_unbalanced", "nearest_seed", "ffd"]
"""
Correctness tests for Member A's modules.   Run:  python -m pytest -q
"""

import math
import random

import numpy as np
import pytest

from planner import admission as adm
from planner.assignment import ffd, mst_cost, nearest_seed, sweep
from planner.generator import generate_city, generate_instance, generate_orders
from planner.models import Graph, Instance, Order, Vehicle
from planner.pipeline import plan
from planner.schedule import simulate_route
from planner.shortest_paths import (
    astar, bellman_ford, build_distance_matrix, dijkstra, floyd_warshall, reconstruct_path,
)


# ------------------------------------------------------------- fixtures
@pytest.fixture(scope="module")
def small_city():
    return generate_city(12, 12, seed=7)


def _reachable(g, s):
    seen, stack = {s}, [s]
    while stack:
        u = stack.pop()
        for v, _, _ in g.adj[u]:
            if v not in seen:
                seen.add(v)
                stack.append(v)
    return seen


# ------------------------------------------------------------- generator
def test_city_is_connected():
    for seed in range(5):
        g = generate_city(15, 15, seed=seed)
        assert len(_reachable(g, 0)) == g.n


def test_edge_weights_positive(small_city):
    assert all(w > 0 and km > 0 for adj in small_city.adj for _, w, km in adj)


def test_orders_valid(small_city):
    orders = generate_orders(small_city, 0, 100, seed=3)
    for o in orders:
        assert 0 <= o.node < small_city.n and o.node != 0
        assert 0.5 <= o.weight <= 25
        assert 0 <= o.ready < o.due <= 480
        assert o.priority in (1, 2, 3)


def test_json_roundtrip(tmp_path):
    inst = generate_instance(grid=10, n_orders=20, seed=1)
    p = tmp_path / "i.json"
    inst.to_json(str(p))
    back = Instance.from_json(str(p))
    assert back.graph.n == inst.graph.n and back.graph.m == inst.graph.m
    assert [o.weight for o in back.orders] == [o.weight for o in inst.orders]


# ------------------------------------------------------- shortest paths
def test_all_sp_algorithms_agree(small_city):
    g = small_city
    FW = floyd_warshall(g)
    for s in [0, 17, 77, g.n - 1]:
        d_dij, _ = dijkstra(g, s)
        d_bf = bellman_ford(g, s)
        assert np.allclose(d_dij, FW[s])
        assert np.allclose(d_bf, FW[s])
        for t in [5, 60, 130]:
            assert math.isclose(astar(g, s, t), FW[s, t], rel_tol=1e-9, abs_tol=1e-9)


def test_dijkstra_hand_example():
    #   0 --1-- 1 --1-- 2 ;  0 --5-- 2   => d(0,2) = 2 via 1
    g = Graph(coords=[(0, 0), (1, 0), (2, 0)], adj=[[], [], []])
    g.add_edge(0, 1, 1.0, 1.0)
    g.add_edge(1, 2, 1.0, 1.0)
    g.add_edge(0, 2, 5.0, 2.0)
    d, par = dijkstra(g, 0)
    assert d == [0.0, 1.0, 2.0]
    assert reconstruct_path(par, 0, 2) == [0, 1, 2]


def test_early_stop_gives_same_targets(small_city):
    targets = [3, 50, 99, 140]
    full, _ = dijkstra(small_city, 10)
    early, _ = dijkstra(small_city, 10, targets)
    for t in targets:
        assert early[t] == full[t]


def test_path_length_matches_distance(small_city):
    dm = build_distance_matrix(small_city, [0, 40, 143], keep_paths=True)
    path = dm.path(0, 2)
    w = {(u, v): t for u in range(small_city.n) for v, t, _ in small_city.adj[u]}
    assert math.isclose(sum(w[(a, b)] for a, b in zip(path, path[1:])), dm.t(0, 2))


@pytest.mark.parametrize("method", ["dijkstra_full", "bellman_ford", "floyd_warshall", "astar"])
def test_matrix_methods_match(small_city, method):
    nodes = [0, 5, 5, 66, 120]          # includes a duplicate node
    ref = build_distance_matrix(small_city, nodes, "dijkstra").D
    assert np.allclose(build_distance_matrix(small_city, nodes, method).D, ref)


def test_triangle_inequality(small_city):
    D = build_distance_matrix(small_city, list(range(0, 144, 9))).D
    k = len(D)
    for i in range(k):
        for j in range(k):
            assert np.all(D[i, j] <= D[i, :] + D[:, j] + 1e-9)


# ------------------------------------------------------------- admission
def _rand_orders(n, seed):
    r = random.Random(seed)
    return [Order(i, 1, round(r.uniform(0.5, 12), 1), 0, 100, 2, r.choice([1, 1, 1, 2, 2, 3]))
            for i in range(n)]


@pytest.mark.parametrize("seed", range(15))
def test_knapsack_dp_is_optimal(seed):
    orders = _rand_orders(14, seed)
    cap = sum(o.weight for o in orders) * 0.5
    a_dp, _ = adm.knapsack_dp(orders, cap)
    a_bf, _ = adm.brute_force(orders, cap)
    assert adm.total_value(a_dp) == adm.total_value(a_bf)
    assert sum(o.weight for o in a_dp) <= cap + 1e-9


@pytest.mark.parametrize("seed", range(10))
def test_greedy_never_beats_dp_and_respects_capacity(seed):
    orders = _rand_orders(60, seed)
    cap = sum(o.weight for o in orders) * 0.6
    a_dp, r_dp = adm.knapsack_dp(orders, cap)
    a_gr, r_gr = adm.greedy_density(orders, cap)
    assert adm.total_value(a_gr) <= adm.total_value(a_dp)
    assert sum(o.weight for o in a_gr) <= cap + 1e-9
    assert len(a_dp) + len(r_dp) == len(a_gr) + len(r_gr) == 60


def test_critical_orders_always_admitted_when_they_fit():
    orders = _rand_orders(40, 99)
    cap = sum(o.weight for o in orders if o.priority == 3) + 5
    admitted, _ = adm.knapsack_dp(orders, cap)
    assert all(o in admitted for o in orders if o.priority == 3)


# ------------------------------------------------------------ assignment
@pytest.fixture(scope="module")
def inst_and_dm():
    inst = generate_instance(grid=20, n_orders=80, n_vehicles=5, capacity=90, seed=5)
    dm = build_distance_matrix(inst.graph, [inst.depot] + [o.node for o in inst.orders])
    return inst, dm


@pytest.mark.parametrize("which", ["sweep", "sweep_unbal", "nearest_seed", "ffd"])
def test_assignment_partition_and_capacity(inst_and_dm, which):
    inst, dm = inst_and_dm
    o, v = inst.orders, inst.vehicles
    if which == "sweep":
        groups, left = sweep(o, v, inst.graph.coords, inst.depot)
    elif which == "sweep_unbal":
        groups, left = sweep(o, v, inst.graph.coords, inst.depot, balance=False)
    elif which == "nearest_seed":
        groups, left = nearest_seed(o, v, dm)
    else:
        groups, left = ffd(o, v)
    flat = [i for g in groups for i in g] + left
    assert sorted(flat) == list(range(len(o)))             # every order exactly once
    for g, veh in zip(groups, v):
        assert sum(o[i].weight for i in g) <= veh.capacity + 1e-9


def test_mst_cost_hand_example():
    D = np.array([[0, 1, 4], [1, 0, 2], [4, 2, 0]], dtype=float)
    assert mst_cost([0, 1, 2], D) == 3.0


# -------------------------------------------------------------- schedule
def test_simulate_route_hand_example():
    g = Graph(coords=[(0, 0), (1, 0), (2, 0)], adj=[[], [], []])
    g.add_edge(0, 1, 10.0, 1.0)
    g.add_edge(1, 2, 10.0, 1.0)
    orders = [Order(0, 1, 1.0, 30, 40, 5, 1),     # arrive t=10, wait till 30, leave 35
              Order(1, 2, 1.0, 0, 40, 5, 1)]      # arrive t=45 -> 5 min late, leave 50
    dm = build_distance_matrix(g, [0, 1, 2])
    s = simulate_route([0, 1], orders, dm, Vehicle(0, 10, 60))
    assert s["arrivals"] == [30.0, 45.0]
    assert s["wait_min"] == 20.0 and s["lateness_min"] == 5.0
    assert s["travel_min"] == 40.0 and s["finish_min"] == 70.0 and s["overtime_min"] == 10.0


# -------------------------------------------------------------- pipeline
def test_pipeline_end_to_end():
    inst = generate_instance(grid=20, n_orders=120, n_vehicles=4, capacity=100, seed=11)
    p = plan(inst)
    s = p.summary()
    assert s["orders_served"] + s["orders_rejected"] == 120
    served = [i for r in p.routes for i in r]
    assert sorted(served) == list(range(len(p.admitted)))
    for g, v in zip(p.groups, inst.vehicles):
        assert sum(p.admitted[i].weight for i in g) <= v.capacity + 1e-9


def test_pipeline_rejects_order_too_heavy_for_any_vehicle():
    inst = generate_instance(grid=15, n_orders=30, n_vehicles=3, capacity=60, seed=2)
    inst.orders[4].weight = 59.0     # fits fleet in aggregate...
    inst.orders[9].weight = 59.0     # ...but two 59 kg + others can't all be placed
    inst.orders[4].priority = inst.orders[9].priority = 1
    p = plan(inst, admission="all")
    served = sorted(i for r in p.routes for i in r)
    assert served == list(range(len(p.admitted)))
    assert len(p.admitted) + len(p.rejected) == 30
    # matrix rows still line up with admitted orders
    assert [p.dm.nodes[i + 1] for i in range(len(p.admitted))] == [o.node for o in p.admitted]
    for g, v in zip(p.groups, inst.vehicles):
        assert sum(p.admitted[i].weight for i in g) <= v.capacity + 1e-9


# ====================================================== improvements (v2)
from planner.assignment import METHODS, assign, fair_shares, relocate
from planner.shortest_paths import auto_workers


@pytest.mark.parametrize("method", METHODS)
def test_every_assign_method_partition_and_capacity(inst_and_dm, method):
    inst, dm = inst_and_dm
    groups, left = assign(method, inst.orders, inst.vehicles, dm, inst.graph.coords, inst.depot)
    assert sorted([i for g in groups for i in g] + left) == list(range(len(inst.orders)))
    for g, v in zip(groups, inst.vehicles):
        assert sum(inst.orders[i].weight for i in g) <= v.capacity + 1e-9


def test_balanced_sweep_is_fairer_than_unbalanced(inst_and_dm):
    inst, dm = inst_and_dm
    o, V, c, d = inst.orders, inst.vehicles, inst.graph.coords, inst.depot
    bal, _ = sweep(o, V, c, d, balance=True)
    unb, _ = sweep(o, V, c, d, balance=False)
    std = lambda gs: np.std([sum(o[i].weight for i in g) for g in gs])
    assert std(bal) < std(unb)


def test_balanced_sweep_respects_mixed_fleet_shares():
    inst = generate_instance(grid=25, n_orders=150, n_vehicles=3, capacity=100, seed=4)
    inst.vehicles[0].capacity = 300                  # one big truck, two small vans
    groups, left = sweep(inst.orders, inst.vehicles, inst.graph.coords, inst.depot)
    loads = [sum(inst.orders[i].weight for i in g) for g in groups]
    share = fair_shares(inst.orders, inst.vehicles)
    biggest = max(o.weight for o in inst.orders)
    for load, s, v in zip(loads, share, inst.vehicles):
        assert load <= v.capacity + 1e-9
        if not left:
            assert abs(load - s) <= 2 * biggest + 1e-9   # within ~a parcel or two of fair share


def test_relocate_never_increases_cost_and_keeps_band(inst_and_dm):
    inst, dm = inst_and_dm
    o, V = inst.orders, inst.vehicles
    groups, _ = sweep(o, V, inst.graph.coords, inst.depot)
    before = sum(mst_cost([0] + [i + 1 for i in g], dm.D) for g in groups)
    moved_in_band_before = [sum(o[i].weight for i in g) for g in groups]
    groups = relocate([list(g) for g in groups], o, V, dm.D, tol=0.10)
    after = sum(mst_cost([0] + [i + 1 for i in g], dm.D) for g in groups)
    assert after <= before + 1e-9
    assert sorted(i for g in groups for i in g) == sorted(i for g in sweep(o, V, inst.graph.coords, inst.depot)[0] for i in g)
    share = fair_shares(o, V)
    for g, s, v, b in zip(groups, share, V, moved_in_band_before):
        load = sum(o[i].weight for i in g)
        assert load <= v.capacity + 1e-9
        # a van only ever moves toward the band, never further outside it
        assert load <= max(b, s * 1.10) + 1e-9


def test_parallel_matrix_equals_serial():
    g = generate_city(30, 30, seed=3)
    nodes = [0] + [o.node for o in generate_orders(g, 0, 40, seed=3)]
    serial = build_distance_matrix(g, nodes, workers=1, keep_paths=True)
    par = build_distance_matrix(g, nodes, workers=2, keep_paths=True)
    assert np.array_equal(serial.D, par.D)
    assert serial.path(0, 7) == par.path(0, 7)


def test_auto_workers_serial_for_small_jobs():
    g = generate_city(10, 10, seed=1)
    assert auto_workers(20, g) == 1


def test_tie_break_keeps_optimal_value_and_prefers_near_orders():
    # two orders with identical weight & value: one near, one far, room for one
    near = Order(0, 1, 5.0, 0, 100, 2, 1)
    far = Order(1, 2, 5.0, 0, 100, 2, 1)
    dd = {0: 3.0, 1: 40.0}
    admitted, _ = adm.knapsack_dp([far, near], 5.0, dd)
    assert admitted == [near]
    for seed in range(10):                       # value stays optimal with tie-break on
        orders = _rand_orders(14, seed)
        dist = {o.id: random.Random(seed + o.id).uniform(1, 60) for o in orders}
        cap = sum(o.weight for o in orders) * 0.5
        assert adm.total_value(adm.knapsack_dp(orders, cap, dist)[0]) == \
               adm.total_value(adm.brute_force(orders, cap)[0])


def test_unreachable_order_rejected_with_reason():
    inst = generate_instance(grid=12, n_orders=25, n_vehicles=3, capacity=80, seed=6)
    g = inst.graph
    g.coords.append((99.0, 99.0))
    g.adj.append([])                              # isolated intersection
    g.__dict__.pop("_tadj", None)
    inst.orders[3].node = g.n - 1
    p = plan(inst)
    s = p.summary()
    assert math.isfinite(s["total_travel_min"])
    assert p.reasons[inst.orders[3].id] == "unreachable"
    assert inst.orders[3] in p.rejected


def test_every_rejected_order_has_a_reason():
    inst = generate_instance(grid=20, n_orders=150, n_vehicles=3, capacity=80, seed=8)   # overloaded
    p = plan(inst)
    assert p.rejected
    assert {o.id for o in p.rejected} == set(p.reasons)


@pytest.mark.parametrize("breakage, msg", [
    (lambda i: setattr(i.orders[0], "weight", -1), "weight"),
    (lambda i: setattr(i.orders[0], "ready", 999), "time window"),
    (lambda i: setattr(i.orders[0], "node", 10**6), "not in the graph"),
    (lambda i: setattr(i, "depot", -5), "depot"),
    (lambda i: setattr(i.vehicles[0], "capacity", 0), "capacity"),
    (lambda i: setattr(i.orders[1], "priority", 7), "priority"),
])
def test_validation_catches_bad_input(breakage, msg):
    inst = generate_instance(grid=10, n_orders=10, n_vehicles=2, seed=1)
    breakage(inst)
    with pytest.raises(ValueError, match=msg):
        plan(inst)


def test_edge_cases_empty_and_single_vehicle():
    inst = generate_instance(grid=10, n_orders=0, n_vehicles=2, seed=1)
    assert plan(inst).summary()["orders_served"] == 0
    inst = generate_instance(grid=15, n_orders=40, n_vehicles=1, capacity=500, seed=2)
    p = plan(inst)
    assert p.summary()["orders_served"] == 40 and len(p.routes) == 1


def test_plan_export_json(tmp_path):
    inst = generate_instance(grid=15, n_orders=60, n_vehicles=3, capacity=60, seed=9)
    p = plan(inst)
    out = tmp_path / "plan.json"
    p.save(str(out), inst)
    import json
    data = json.loads(out.read_text())
    served = sum(len(v["stops"]) for v in data["vehicles"])
    assert served == data["summary"]["orders_served"]
    assert len(data["rejected"]) == data["summary"]["orders_rejected"]
    assert all(r["reason"] in data["reasons_legend"] for r in data["rejected"])


def test_fast_mst_matches_numpy_mst():
    from planner.assignment import _mst_rows
    rng = np.random.default_rng(0)
    for m in [2, 3, 7, 15, 30]:
        P = rng.random((m, 2)) * 10
        D = np.sqrt(((P[:, None] - P[None]) ** 2).sum(2))
        rows = list(range(m))
        assert math.isclose(_mst_rows(rows, D.tolist()), mst_cost(rows, D))
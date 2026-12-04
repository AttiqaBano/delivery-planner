"""
Module 1 (Member A) - realistic synthetic data generator.

Why synthetic?  Real city road data (OpenStreetMap) needs internet + extra
libraries, and real order data is private.  We generate data whose *shape*
matches a real city instead, and we state every assumption:

City road network
  * A jittered grid of intersections (spacing ~250 m, like a planned sector
    of Islamabad).
  * Every 5th row/column is an arterial road (50 km/h), the rest are local
    streets (25 km/h).
  * The city centre is congested: travel time is multiplied by up to 1.6x
    close to the centre.
  * ~12% of local street segments are removed (dead ends, parks, blocks),
    but a random spanning tree is always kept, so the graph stays connected.

Orders
  * Customers cluster around a few residential "hotspots" (Gaussian blobs)
    plus 20% uniform background noise.
  * Parcel weights are log-normal (many light parcels, a few heavy ones),
    clipped to [0.5, 25] kg.
  * Priority mix: 70% standard, 20% express, 10% critical.
  * Time windows inside an 8-hour shift; higher priority => narrower window.
"""

from __future__ import annotations

import math
import random
from typing import List, Optional

import numpy as np

from .models import Graph, Instance, Order, Vehicle

LOCAL_KMH = 25.0
ARTERIAL_KMH = 50.0
SHIFT_MIN = 480.0


class _DSU:
    """Union-Find with path halving + union by size (used for the spanning tree)."""

    def __init__(self, n: int):
        self.p = list(range(n))
        self.s = [1] * n

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: int, b: int) -> bool:
        a, b = self.find(a), self.find(b)
        if a == b:
            return False
        if self.s[a] < self.s[b]:
            a, b = b, a
        self.p[b] = a
        self.s[a] += self.s[b]
        return True


def generate_city(
    rows: int,
    cols: int,
    spacing_km: float = 0.25,
    removal_prob: float = 0.12,
    arterial_every: int = 5,
    seed: Optional[int] = None,
) -> Graph:
    rng = random.Random(seed)
    n = rows * cols
    coords = []
    for r in range(rows):
        for c in range(cols):
            jx = rng.uniform(-0.2, 0.2) * spacing_km
            jy = rng.uniform(-0.2, 0.2) * spacing_km
            coords.append((c * spacing_km + jx, r * spacing_km + jy))

    cx = (cols - 1) * spacing_km / 2
    cy = (rows - 1) * spacing_km / 2
    radius = math.hypot(cx, cy) or 1.0

    # candidate edges: right and down neighbours of each grid cell
    cand = []
    for r in range(rows):
        for c in range(cols):
            u = r * cols + c
            if c + 1 < cols:
                cand.append((u, u + 1, r % arterial_every == 0))
            if r + 1 < rows:
                cand.append((u, u + cols, c % arterial_every == 0))

    # random spanning tree first (Kruskal with random order) => connectivity
    rng.shuffle(cand)
    dsu = _DSU(n)
    keep = []
    rest = []
    for e in cand:
        (keep if dsu.union(e[0], e[1]) else rest).append(e)
    for e in rest:
        is_arterial = e[2]
        if is_arterial or rng.random() > removal_prob:
            keep.append(e)

    g = Graph(coords=coords, adj=[[] for _ in range(n)])
    for u, v, arterial in keep:
        (x1, y1), (x2, y2) = coords[u], coords[v]
        km = math.hypot(x1 - x2, y1 - y2)
        speed = ARTERIAL_KMH if arterial else LOCAL_KMH
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        closeness = 1.0 - min(1.0, math.hypot(mx - cx, my - cy) / radius)
        congestion = 1.0 + 0.6 * closeness ** 2 * rng.uniform(0.7, 1.0)
        minutes = km / speed * 60.0 * congestion
        g.add_edge(u, v, round(minutes, 4), round(km, 4))
    return g


def nearest_nodes(graph: Graph, points: np.ndarray) -> List[int]:
    """Snap (x, y) points to their nearest graph node (vectorised, O(P*V))."""
    xy = np.asarray(graph.coords)
    out = []
    for chunk in np.array_split(points, max(1, len(points) // 256 + 1)):
        if len(chunk) == 0:
            continue
        d2 = ((chunk[:, None, :] - xy[None, :, :]) ** 2).sum(axis=2)
        out.extend(int(i) for i in d2.argmin(axis=1))
    return out


def generate_orders(
    graph: Graph,
    depot: int,
    n_orders: int,
    n_hotspots: int = 5,
    seed: Optional[int] = None,
) -> List[Order]:
    rng = np.random.default_rng(seed)
    xy = np.asarray(graph.coords)
    lo, hi = xy.min(axis=0), xy.max(axis=0)
    span = hi - lo

    centres = lo + rng.random((n_hotspots, 2)) * span
    sigma = 0.08 * span.mean()
    pts = []
    for _ in range(n_orders):
        if rng.random() < 0.2:
            pts.append(lo + rng.random(2) * span)
        else:
            c = centres[rng.integers(n_hotspots)]
            pts.append(np.clip(rng.normal(c, sigma), lo, hi))
    nodes = nearest_nodes(graph, np.array(pts))

    orders = []
    for i, node in enumerate(nodes):
        if node == depot:  # nobody orders to the depot itself
            node = (node + 1) % graph.n
        weight = float(np.clip(rng.lognormal(mean=1.2, sigma=0.8), 0.5, 25.0))
        p = rng.random()
        priority = 3 if p < 0.10 else (2 if p < 0.30 else 1)
        width = {1: rng.uniform(120, 240), 2: rng.uniform(60, 120), 3: rng.uniform(30, 60)}[priority]
        ready = float(rng.uniform(0, SHIFT_MIN - width - 20))
        orders.append(
            Order(
                id=i,
                node=int(node),
                weight=round(weight, 2),
                ready=round(ready, 1),
                due=round(ready + width, 1),
                service=round(float(rng.uniform(2, 5)), 1),
                priority=int(priority),
            )
        )
    return orders


def generate_instance(
    grid: int = 50,
    n_orders: int = 200,
    n_vehicles: int = 8,
    capacity: float = 150.0,
    seed: Optional[int] = 42,
) -> Instance:
    """One-call helper: a grid x grid city, depot near a corner (like a warehouse
    on the city edge), n_orders orders and a homogeneous fleet."""
    g = generate_city(grid, grid, seed=seed)
    depot = int(grid // 10) * grid + int(grid // 10)
    orders = generate_orders(g, depot, n_orders, seed=seed)
    vehicles = [Vehicle(id=k, capacity=capacity, shift_end=SHIFT_MIN) for k in range(n_vehicles)]
    meta = {"grid": grid, "nodes": g.n, "edges": g.m, "seed": seed}
    return Instance(graph=g, depot=depot, orders=orders, vehicles=vehicles, meta=meta)

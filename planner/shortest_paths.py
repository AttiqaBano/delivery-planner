"""
Module 2 (Member A) - shortest paths and the distance matrix.

Every later module (assignment, routing, evaluation) needs the travel time
between every pair of "interesting" nodes: the depot and the customer nodes.
With k interesting nodes in a city of V intersections and E roads, this is
the classic *many-to-many shortest path* problem.

Candidates implemented here (all four are used in experiments/):

| algorithm                       | time for k sources      | memory   |
|---------------------------------|-------------------------|----------|
| Dijkstra (binary heap) x k      | O(k (V + E) log V)      | O(V + E) |
|   + early stop at last target   | same worst case, faster |          |
| Bellman-Ford x k                | O(k V E)                | O(V + E) |
| Floyd-Warshall (all pairs)      | O(V^3)                  | O(V^2)   |
| A* per pair                     | O(k^2 (V + E) log V)    | O(V + E) |

Chosen design: Dijkstra with a binary heap, run once per interesting node,
stopping early once every target is settled, with the k independent runs
spread over all CPU cores for large inputs.  Justification is in
docs/REPORT_PART_A.md, section A.3.
"""

from __future__ import annotations

import atexit
import heapq
import math
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .models import Graph

INF = math.inf


# ---------------------------------------------------------------- Dijkstra
def dijkstra(
    graph: Graph, src: int, targets: Optional[Iterable[int]] = None
) -> Tuple[List[float], List[int]]:
    """Single-source shortest travel times.

    Uses a binary heap with *lazy deletion*: instead of decrease-key we push a
    new (dist, node) pair and skip stale pairs when popped.  The heap then
    holds at most E entries, so each push/pop is O(log E) = O(log V).

    If `targets` is given we stop as soon as all of them have been popped
    (settled) - correct because a popped node's distance is final
    (Dijkstra's greedy-choice property for non-negative weights).

    Returns (dist, parent).  parent[v] = -1 for src / unreachable.
    """
    return _dijkstra_adj(graph.time_adj(), src, targets)


def _dijkstra_adj(adj, src: int, targets: Optional[Iterable[int]] = None):
    """The actual Dijkstra loop on a plain adjacency list [(v, minutes), ...].
    Kept separate from Graph so worker processes can run it cheaply."""
    n = len(adj)
    dist = [INF] * n
    parent = [-1] * n
    done = [False] * n
    dist[src] = 0.0
    is_target = None
    remaining = 0
    if targets is not None:
        is_target = [False] * n           # O(1) membership test, no hashing
        for t in targets:
            if t != src and not is_target[t]:
                is_target[t] = True
                remaining += 1
        if remaining == 0:
            return dist, parent
    heap = [(0.0, src)]
    pop, push = heapq.heappop, heapq.heappush   # local names = faster in CPython
    while heap:
        d, u = pop(heap)
        if done[u]:
            continue                      # stale entry (lazy deletion)
        done[u] = True
        if is_target is not None and is_target[u]:
            remaining -= 1
            if remaining == 0:
                break                     # early termination
        for v, w in adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                parent[v] = u
                push(heap, (nd, v))
    return dist, parent


def reconstruct_path(parent: Sequence[int], src: int, dst: int) -> List[int]:
    """Walk parent pointers back from dst. O(path length)."""
    if src == dst:
        return [src]
    path = [dst]
    while path[-1] != src:
        p = parent[path[-1]]
        if p == -1:
            return []                     # unreachable
        path.append(p)
    path.reverse()
    return path


# ------------------------------------------------------------ Bellman-Ford
def bellman_ford(graph: Graph, src: int) -> List[float]:
    """O(V E). Works with negative edges (we have none) - alternative #1.
    Includes the standard 'stop when a full pass changes nothing' optimisation."""
    n = graph.n
    dist = [INF] * n
    dist[src] = 0.0
    edges = [(u, v, w) for u in range(n) for v, w, _ in graph.adj[u]]
    for _ in range(n - 1):
        changed = False
        for u, v, w in edges:
            du = dist[u]
            if du + w < dist[v]:
                dist[v] = du + w
                changed = True
        if not changed:
            break
    return dist


# ---------------------------------------------------------- Floyd-Warshall
def floyd_warshall(graph: Graph) -> np.ndarray:
    """All-pairs O(V^3) time, O(V^2) memory - alternative #2.

    The k-loop is the textbook DP  D_k[i][j] = min(D_{k-1}[i][j],
    D_{k-1}[i][k] + D_{k-1}[k][j]); the i, j loops are vectorised with numpy
    (otherwise pure Python could not get past ~300 nodes).  Still O(V^3)
    arithmetic, and the V x V matrix is what kills it on big cities:
    10,000 nodes => 10^8 floats = 800 MB.
    """
    n = graph.n
    D = np.full((n, n), np.inf)
    np.fill_diagonal(D, 0.0)
    for u in range(n):
        for v, w, _ in graph.adj[u]:
            if w < D[u, v]:
                D[u, v] = w
    for k in range(n):
        np.minimum(D, D[:, k, None] + D[None, k, :], out=D)
    return D


# ---------------------------------------------------------------------- A*
def astar(graph: Graph, src: int, dst: int, vmax: Optional[float] = None) -> float:
    """Point-to-point A* - alternative #3.

    h(v) = straight-line distance(v, dst) / fastest speed in the network.
    That never overestimates the true travel time => admissible and
    consistent => A* returns the optimal distance.
    """
    if vmax is None:
        vmax = graph.max_speed_km_per_min()
    tx, ty = graph.coords[dst]
    coords = graph.coords

    def h(v: int) -> float:
        x, y = coords[v]
        return math.hypot(x - tx, y - ty) / vmax

    n = graph.n
    g = [INF] * n
    g[src] = 0.0
    closed = [False] * n
    heap = [(h(src), src)]
    while heap:
        _f, u = heapq.heappop(heap)
        if closed[u]:
            continue
        if u == dst:
            return g[u]
        closed[u] = True
        for v, w, _ in graph.adj[u]:
            ng = g[u] + w
            if ng < g[v]:
                g[v] = ng
                heapq.heappush(heap, (ng + h(v), v))
    return INF


# ------------------------------------------------- parallel Dijkstra (k sources)
# The k searches are completely independent, so they can run on different CPU
# cores at the same time.  Total WORK is unchanged - O(k (V+E) log V) - but the
# wall-clock time can drop by up to the number of cores.
#
# Catch (measured on a Windows laptop): starting worker processes is slow on
# Windows (each one re-imports Python + numpy), so for medium inputs parallel
# was SLOWER (4,900 nodes / 300 stops: 2.7 s serial vs 5.5 s parallel) and
# only paid off on the largest city.  Hence:
#   * a high threshold before going parallel (PARALLEL_MIN_WORK),
#   * at most MAX_AUTO_WORKERS processes (laptop "cores" are often
#     hyper-threads that add little),
#   * ONE pool kept alive and reused, so the start-up cost is paid once
#     per program run, not once per matrix.
# experiments/bench_workers.py measures the best setting on your machine.

PARALLEL_MIN_WORK = 10_000_000     # k * (V + 2E) below this -> serial
MAX_AUTO_WORKERS = 4
_POOL: Optional[ProcessPoolExecutor] = None
_POOL_SIZE = 0


def _get_pool(workers: int) -> ProcessPoolExecutor:
    global _POOL, _POOL_SIZE
    if _POOL is None or _POOL_SIZE != workers:
        if _POOL is not None:
            _POOL.shutdown()
        _POOL = ProcessPoolExecutor(max_workers=workers)
        _POOL_SIZE = workers
        atexit.register(_POOL.shutdown)
    return _POOL


def _worker_run(job):
    adj, sources, targets, early, keep_paths = job
    out = []
    for s in sources:
        dist, par = _dijkstra_adj(adj, s, targets if early else None)
        out.append(([dist[v] for v in targets], par if keep_paths else None))
    return out


def auto_workers(k: int, graph: Graph) -> int:
    """1 (serial) unless the job is big enough to repay process start-up."""
    if k * (graph.n + 2 * graph.m) < PARALLEL_MIN_WORK:
        return 1
    return max(1, min(os.cpu_count() or 1, MAX_AUTO_WORKERS, k))


def _dijkstra_many(graph: Graph, sources: List[int], early: bool, keep_paths: bool,
                   workers: Optional[int]):
    """Run Dijkstra from every source; returns [(row, parents_or_None), ...]."""
    if workers is None:
        workers = auto_workers(len(sources), graph)
    adj = graph.time_adj()
    if workers > 1:
        try:
            # sources dealt round-robin so every worker gets a similar mix
            jobs = [(adj, sources[w::workers], sources, early, keep_paths) for w in range(workers)]
            parts = list(_get_pool(workers).map(_worker_run, jobs))
            results = [None] * len(sources)
            for w, part in enumerate(parts):
                for j, res in enumerate(part):
                    results[w + j * workers] = res
            return results
        except Exception:      # e.g. platform without process support -> serial fallback
            pass
    results = []
    for s in sources:
        dist, par = _dijkstra_adj(adj, s, sources if early else None)
        results.append(([dist[v] for v in sources], par if keep_paths else None))
    return results


# ---------------------------------------------------------- distance matrix
class DistanceMatrix:
    """k x k travel-time matrix between the depot and customer nodes.

    `nodes[i]` is the graph node of matrix row i.  By convention the depot is
    always row 0 (see pipeline.build_matrix).  `path(i, j)` returns the real
    road path (list of graph nodes) - used by Member B for map plots.
    """

    def __init__(self, nodes: List[int], D: np.ndarray, parents: Optional[Dict[int, List[int]]] = None):
        self.nodes = nodes
        self.D = D
        self.index = {v: i for i, v in enumerate(nodes)}
        self._parents = parents or {}

    def __len__(self) -> int:
        return len(self.nodes)

    def t(self, i: int, j: int) -> float:
        """Travel time between matrix indices i and j."""
        return float(self.D[i, j])

    def path(self, i: int, j: int) -> List[int]:
        src, dst = self.nodes[i], self.nodes[j]
        if src not in self._parents:
            raise ValueError("matrix was built with keep_paths=False")
        return reconstruct_path(self._parents[src], src, dst)


def build_distance_matrix(
    graph: Graph,
    nodes: Sequence[int],
    method: str = "dijkstra",
    keep_paths: bool = False,
    workers: Optional[int] = None,
) -> DistanceMatrix:
    """Compute the travel-time matrix between `nodes` (duplicates allowed).

    method : 'dijkstra' (early stop, default), 'dijkstra_full', 'bellman_ford',
             'floyd_warshall', 'astar'
    workers: CPU processes for the Dijkstra methods. None = automatic
             (serial for small inputs, all cores for big ones), 1 = serial.
    """
    nodes = list(nodes)
    uniq = list(dict.fromkeys(nodes))          # dedupe, keep order
    pos = {v: i for i, v in enumerate(uniq)}
    k = len(uniq)
    U = np.zeros((k, k))
    parents: Dict[int, List[int]] = {}

    if method in ("dijkstra", "dijkstra_full"):
        results = _dijkstra_many(graph, uniq, method == "dijkstra", keep_paths, workers)
        for i, (row, par) in enumerate(results):
            U[i] = row
            if keep_paths:
                parents[uniq[i]] = par
    elif method == "bellman_ford":
        for i, s in enumerate(uniq):
            dist = bellman_ford(graph, s)
            U[i] = [dist[v] for v in uniq]
    elif method == "floyd_warshall":
        full = floyd_warshall(graph)
        U = full[np.ix_(uniq, uniq)]
    elif method == "astar":
        vmax = graph.max_speed_km_per_min()
        for i, s in enumerate(uniq):
            for j, t in enumerate(uniq):
                U[i, j] = 0.0 if i == j else astar(graph, s, t, vmax)
    else:
        raise ValueError(f"unknown shortest-path method {method!r}")

    idx = [pos[v] for v in nodes]
    D = U[np.ix_(idx, idx)]
    return DistanceMatrix(nodes, D, parents)
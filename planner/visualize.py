"""
Plotting helpers.
  * plot_city_and_clusters  - Member A: road network + orders coloured by vehicle
  * plot_routes             - Member B: TODO, draw real road paths of each route
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def plot_city_and_clusters(inst, plan, path: str, title: str = "") -> None:
    g = inst.graph
    fig, ax = plt.subplots(figsize=(9.5, 8))
    segs_x, segs_y = [], []
    for u in range(g.n):
        for v, _t, _km in g.adj[u]:
            if u < v:
                segs_x += [g.coords[u][0], g.coords[v][0], None]
                segs_y += [g.coords[u][1], g.coords[v][1], None]
    ax.plot(segs_x, segs_y, color="#d0d0d0", linewidth=0.5, zorder=1)

    cmap = plt.get_cmap("tab10" if len(plan.groups) <= 10 else "tab20")
    for k, grp in enumerate(plan.groups):
        xs = [g.coords[plan.admitted[i].node][0] for i in grp]
        ys = [g.coords[plan.admitted[i].node][1] for i in grp]
        ax.scatter(xs, ys, s=18, color=cmap(k % cmap.N), label=f"vehicle {k}", zorder=3)
    if plan.rejected:
        ax.scatter([g.coords[o.node][0] for o in plan.rejected],
                   [g.coords[o.node][1] for o in plan.rejected],
                   s=22, marker="x", color="black", label="rejected", zorder=3)
    dx, dy = g.coords[inst.depot]
    ax.scatter([dx], [dy], s=180, marker="*", color="red", edgecolor="black", label="depot", zorder=4)
    ax.set_aspect("equal")
    ax.set_xlabel("km")
    ax.set_ylabel("km")
    ax.set_title(title or "Orders assigned to vehicles")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_routes(inst, plan, path: str) -> None:
    """TODO (Member B): draw each vehicle's route along real roads using
    plan.dm.path(i, j) (build the plan with keep_paths=True)."""
    raise NotImplementedError("Member B: implement plot_routes")

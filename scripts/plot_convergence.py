#!/usr/bin/env python3
"""Render the 4-panel RRT* convergence figure from snapshot files.

Reads `env.txt` + `snap_0.txt ... snap_N.txt` produced by
`bin/convergence_viz` and writes a single PNG showing tree growth and
solution refinement over time.

Usage:
    python3 scripts/plot_convergence.py <dir> [--out results/convergence.png]
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.collections as mcoll


def _read_env(path: pathlib.Path):
    lines = [ln for ln in path.read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    xmin, xmax, ymin, ymax = map(float, lines[0].split())
    start = tuple(map(float, lines[1].split()))
    goal  = tuple(map(float, lines[2].split()))
    n_obs = int(lines[3])
    obstacles = [tuple(map(float, lines[4 + i].split()))
                 for i in range(n_obs)]
    return (xmin, xmax, ymin, ymax), start, goal, obstacles


def _read_snapshot(path: pathlib.Path):
    lines = [ln for ln in path.read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    i = 0
    budget = float(lines[i]); i += 1
    succ, cost, ttfs = lines[i].split(); i += 1
    success = bool(int(succ))
    cost = float(cost)
    ttfs = float(ttfs)
    n_nodes = int(lines[i]); i += 1
    nodes = []
    for _ in range(n_nodes):
        x, y, p, c = lines[i].split(); i += 1
        nodes.append((float(x), float(y), int(p), float(c)))
    n_plan = int(lines[i]); i += 1
    plan = []
    for _ in range(n_plan):
        x, y = lines[i].split(); i += 1
        plan.append((float(x), float(y)))
    return {
        "budget":  budget,
        "success": success,
        "cost":    cost,
        "ttfs":    ttfs,
        "nodes":   nodes,
        "plan":    plan,
    }


def _tree_edges(nodes):
    """List of ((x0,y0),(x1,y1)) pairs, one per parent->child edge."""
    out = []
    for x, y, p, _c in nodes:
        if p < 0:
            continue
        px, py, _pp, _pc = nodes[p]
        out.append(((px, py), (x, y)))
    return out


def _draw_panel(ax, env, start, goal, snap):
    (xmin, xmax, ymin, ymax) = env[0]
    obstacles = env[3]

    # Obstacles.
    for (x0, y0, x1, y1) in obstacles:
        ax.add_patch(mpatches.Rectangle(
            (x0, y0), x1 - x0, y1 - y0,
            facecolor="#e74c3c", edgecolor="#c0392b", linewidth=0.6, zorder=2))

    # Tree edges. Use a LineCollection for speed at 10k+ nodes.
    edges = _tree_edges(snap["nodes"])
    if edges:
        lc = mcoll.LineCollection(
            edges, colors="#4a90e2", linewidths=0.35, alpha=0.55, zorder=3)
        ax.add_collection(lc)

    # Best plan.
    if snap["plan"]:
        xs = [p[0] for p in snap["plan"]]
        ys = [p[1] for p in snap["plan"]]
        ax.plot(xs, ys, color="#e63946", linewidth=2.2, zorder=4)

    # Start + goal markers.
    ax.plot([start[0]], [start[1]], marker="o", markersize=7,
            markerfacecolor="#f1c40f", markeredgecolor="black",
            linestyle="None", zorder=5)
    ax.add_patch(mpatches.Rectangle(
        (goal[0] - 0.5, goal[1] - 0.5), 1.0, 1.0,
        facecolor="#d23fee", edgecolor="black", linewidth=0.8, zorder=5))

    # Cosmetics.
    ax.set_xlim(xmin, xmax)
    ax.set_ylim(ymin, ymax)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#95a5a6")
        spine.set_linewidth(0.8)

    # Title: budget + cost.
    n_nodes = len(snap["nodes"])
    if snap["success"]:
        title = (f"t = {snap['budget']:.2f}s   "
                 f"nodes = {n_nodes:,}   "
                 f"cost = {snap['cost']:.2f}")
    else:
        title = (f"t = {snap['budget']:.2f}s   "
                 f"nodes = {n_nodes:,}   "
                 f"(no solution yet)")
    ax.set_title(title, fontsize=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=pathlib.Path,
                    help="directory containing env.txt + snap_*.txt")
    ap.add_argument("--out", type=pathlib.Path, default=None,
                    help="output PNG (defaults to <dir>/convergence.png)")
    ap.add_argument("--suptitle", type=str,
                    default="Growth of the RRT* tree over time & its "
                            "effect on the solution")
    args = ap.parse_args()

    snap_paths = sorted(args.dir.glob("snap_*.txt"))
    if not snap_paths:
        print(f"no snap_*.txt in {args.dir}", file=sys.stderr)
        sys.exit(1)

    env = _read_env(args.dir / "env.txt")
    snaps = [_read_snapshot(p) for p in snap_paths]

    n = len(snaps)
    fig, axes = plt.subplots(1, n, figsize=(3.5 * n, 3.8),
                             constrained_layout=True)
    if n == 1:
        axes = [axes]
    for ax, snap in zip(axes, snaps):
        _draw_panel(ax, env, env[1], env[2], snap)

    fig.suptitle(args.suptitle, fontsize=13, fontstyle="italic")

    out = args.out or (args.dir / "convergence.png")
    fig.savefig(out, dpi=160)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()

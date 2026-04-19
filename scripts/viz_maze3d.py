#!/usr/bin/env python3
"""Render an animated GIF of a point robot executing a plan in a 3D maze.

The plan file is produced by bin/rrt_star[_omp] --env maze3d (same format
as the arm plan: first line is the map path, subsequent lines are
"x,y,z," triples).

Example:
    python scripts/viz_maze3d.py \\
        --plan results/maze_mixed_demo.txt \\
        --out  results/maze_mixed_demo.gif \\
        --fps 20 --every 2

Notes:
    Rendering 3D voxels in matplotlib is slow for large grids (>~40^3),
    so the background obstacles are drawn once and the only per-frame
    work is updating the moving marker + the end-effector trail. For
    larger grids, use --style scatter (default) which is much faster.
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
import numpy as np

from mpl_toolkits.mplot3d.art3d import Line3DCollection  # noqa: F401  (side-effect import)


# ---------- plan / map I/O ------------------------------------------------

def load_map(path: pathlib.Path) -> np.ndarray:
    with path.open("r") as f:
        header = {}
        for _ in range(3):
            line = f.readline()
            if not line:
                raise ValueError(f"Truncated header in {path}")
            key, val = line.split()
            header[key] = int(val)
        remainder = f.read()
    X, Y, Z = header["xsize"], header["ysize"], header["zsize"]
    chars = [c for c in remainder if c in "01"]
    if len(chars) != X * Y * Z:
        raise ValueError(f"Expected {X*Y*Z} chars in {path}, got {len(chars)}")
    grid = np.fromiter((int(c) for c in chars), dtype=np.uint8, count=X * Y * Z)
    return grid.reshape((Z, Y, X))


def parse_plan(path: pathlib.Path) -> tuple[pathlib.Path, np.ndarray]:
    with path.open("r") as f:
        lines = [ln.rstrip() for ln in f if ln.strip()]
    raw = pathlib.Path(lines[0])
    if raw.is_absolute():
        map_path = raw
    else:
        project_root = pathlib.Path(__file__).resolve().parents[1]
        candidates = [pathlib.Path.cwd() / raw, path.parent / raw,
                      path.parent.parent / raw, project_root / raw]
        map_path = next((c for c in candidates if c.exists()), candidates[0])
    rows = []
    for ln in lines[1:]:
        parts = [p for p in ln.split(",") if p != ""]
        if len(parts) != 3:
            continue
        rows.append([float(x) for x in parts])
    return map_path, np.asarray(rows, dtype=np.float64)


# ---------- drawing helpers ----------------------------------------------

def obstacle_centers(grid: np.ndarray, surface_only: bool = True) -> np.ndarray:
    """Return (N, 3) array of voxel *center* coordinates (x, y, z).

    When ``surface_only`` is True we only return occupied voxels that
    have at least one free 6-neighbor. This gives "wall surfaces" and
    removes the solid interior of thick walls / the outer shell, so the
    plan inside the maze is clearly visible against a much sparser cloud.
    """
    if not surface_only:
        zz, yy, xx = np.nonzero(grid)
        return np.stack([xx + 0.5, yy + 0.5, zz + 0.5], axis=1)

    occ = grid > 0
    pad = np.ones_like(occ)
    # mark voxels that are occupied AND have at least one free 6-neighbor
    # (including outside-grid as "free" so the outer shell surfaces show up).
    free = ~occ
    has_free_nbr = np.zeros_like(occ)
    # shifts along each axis; out-of-bounds counts as free.
    for ax in range(3):
        for delta in (-1, +1):
            shifted = np.roll(free, delta, axis=ax)
            if delta == -1:
                sl = [slice(None)] * 3; sl[ax] = -1
                shifted[tuple(sl)] = True
            else:
                sl = [slice(None)] * 3; sl[ax] =  0
                shifted[tuple(sl)] = True
            has_free_nbr |= shifted
    surface = occ & has_free_nbr
    zz, yy, xx = np.nonzero(surface)
    return np.stack([xx + 0.5, yy + 0.5, zz + 0.5], axis=1)


def setup_scene(ax, grid: np.ndarray, style: str) -> None:
    Z, Y, X = grid.shape
    ax.set_xlim(0, X); ax.set_ylim(0, Y); ax.set_zlim(0, Z)
    # Equal aspect ratio. mpl3d honors this via set_box_aspect.
    ax.set_box_aspect((X, Y, Z))
    ax.set_xlabel("x"); ax.set_ylabel("y"); ax.set_zlabel("z")
    ax.grid(False)
    # Light coordinate-axis lines.
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    # Subtle background.
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_edgecolor("#888")
        pane.set_alpha(0.08)

    if style == "voxels":
        # Matplotlib expects an (X, Y, Z) boolean array.
        occ = (grid > 0).transpose(2, 1, 0)
        facecolor = np.zeros(occ.shape + (4,), dtype=np.float32)
        facecolor[..., 0] = 0.45
        facecolor[..., 1] = 0.45
        facecolor[..., 2] = 0.55
        facecolor[..., 3] = 0.28  # low alpha so we can see the path through
        ax.voxels(occ, facecolors=facecolor, edgecolors=(0, 0, 0, 0.25),
                  linewidth=0.15)
    else:
        # Scatter mode: much faster for dense maps. One marker per voxel
        # center, square marker, small size.
        pts = obstacle_centers(grid)
        if len(pts) > 0:
            s = max(2.0, 12.0 * (40.0 / max(X, Y, Z)) ** 2)
            ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2],
                       s=s, c="#3a3a48", marker="s",
                       alpha=0.35, linewidths=0, depthshade=False)


def draw_plan_static(ax, plan: np.ndarray) -> None:
    ax.plot(plan[:, 0], plan[:, 1], plan[:, 2],
            color="#1f77b4", lw=2.8, alpha=1.0, label="plan",
            solid_capstyle="round")
    # Start and goal markers.
    ax.scatter(plan[0, 0], plan[0, 1], plan[0, 2],
               c="#2ca02c", s=90, edgecolors="k", linewidths=0.6,
               label="start", depthshade=False)
    ax.scatter(plan[-1, 0], plan[-1, 1], plan[-1, 2],
               c="#d62728", s=90, edgecolors="k", linewidths=0.6,
               marker="*", label="goal", depthshade=False)


# ---------- animation -----------------------------------------------------

def animate(grid: np.ndarray, plan: np.ndarray, out: pathlib.Path,
            fps: int, every: int, style: str, show_trail: bool,
            rotate: bool, title_prefix: str = "") -> None:
    # Subsample the plan if the user asked (--every N).
    frames = plan[::max(1, every)]
    if np.any(frames[-1] != plan[-1]):
        frames = np.vstack([frames, plan[-1][None, :]])

    fig = plt.figure(figsize=(7.5, 7.0), dpi=110)
    ax = fig.add_subplot(111, projection="3d")

    setup_scene(ax, grid, style)
    draw_plan_static(ax, plan)

    Z, Y, X = grid.shape
    total = len(frames)
    prefix = f"{title_prefix}   " if title_prefix else ""
    base_title = f"{prefix}maze3d plan  ({X}x{Y}x{Z}, {len(plan)} waypoints)"
    title = ax.set_title(base_title)

    (marker,) = ax.plot([frames[0, 0]], [frames[0, 1]], [frames[0, 2]],
                        marker="o", color="#ff7f0e", markersize=9,
                        markeredgecolor="k", linestyle="None")

    trail_line = None
    if show_trail:
        (trail_line,) = ax.plot([], [], [], color="#ff7f0e", lw=2.0,
                                alpha=0.85)

    ax.legend(loc="upper left", fontsize=9, framealpha=0.85)

    # Fixed camera by default; if --rotate is passed we slowly orbit.
    az0 = -60
    el0 = 25
    ax.view_init(elev=el0, azim=az0)

    def update(i: int):
        p = frames[i]
        marker.set_data_3d([p[0]], [p[1]], [p[2]])
        if trail_line is not None:
            trail_line.set_data_3d(frames[:i + 1, 0],
                                   frames[:i + 1, 1],
                                   frames[:i + 1, 2])
        if rotate:
            ax.view_init(elev=el0, azim=az0 + 360.0 * i / max(1, total - 1))
        title.set_text(f"{prefix}maze3d plan  ({X}x{Y}x{Z})   "
                       f"step {i+1}/{total}")
        return (marker,) + ((trail_line,) if trail_line is not None else ())

    anim = FuncAnimation(fig, update, frames=total, interval=1000.0 / fps,
                         blit=False)

    out.parent.mkdir(parents=True, exist_ok=True)
    writer = PillowWriter(fps=fps)
    print(f"[viz_maze3d] writing {out} ({total} frames at {fps} fps)",
          file=sys.stderr)
    anim.save(str(out), writer=writer)
    plt.close(fig)


def save_static_png(grid: np.ndarray, plan: np.ndarray,
                    out: pathlib.Path, style: str,
                    title_prefix: str = "") -> None:
    Z, Y, X = grid.shape
    fig = plt.figure(figsize=(7.5, 7.0), dpi=130)
    ax = fig.add_subplot(111, projection="3d")
    setup_scene(ax, grid, style)
    draw_plan_static(ax, plan)
    prefix = f"{title_prefix}   " if title_prefix else ""
    ax.set_title(f"{prefix}maze3d plan  ({X}x{Y}x{Z}, {len(plan)} waypoints)")
    ax.legend(loc="upper left", fontsize=9, framealpha=0.85)
    ax.view_init(elev=25, azim=-60)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"[viz_maze3d] wrote preview {out}", file=sys.stderr)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, type=pathlib.Path,
                    help="Plan file produced by rrt_star --env maze3d.")
    ap.add_argument("--map", type=pathlib.Path,
                    help="Override map path (defaults to the one in the plan).")
    ap.add_argument("--out", type=pathlib.Path,
                    help="Output GIF path. Required unless --preview is set.")
    ap.add_argument("--preview", type=pathlib.Path,
                    help="Also save a static PNG preview to this path.")
    ap.add_argument("--fps",   type=int,   default=20)
    ap.add_argument("--every", type=int,   default=1,
                    help="Subsample: use every N-th plan waypoint (default 1).")
    ap.add_argument("--style", choices=["scatter", "voxels"], default="scatter",
                    help="Obstacle style. 'scatter' is fast; 'voxels' is "
                         "prettier but slow for grids >~40^3.")
    ap.add_argument("--no-trail", action="store_true",
                    help="Disable the orange trail along the path.")
    ap.add_argument("--rotate", action="store_true",
                    help="Slowly orbit the camera during playback.")
    ap.add_argument("--title", default="",
                    help="Optional title prefix shown above each frame.")
    args = ap.parse_args()

    map_path, plan = parse_plan(args.plan)
    if args.map is not None:
        map_path = args.map

    grid = load_map(map_path)
    Z, Y, X = grid.shape
    print(f"[viz_maze3d] map {map_path} ({X}x{Y}x{Z}), "
          f"{len(plan)} waypoints", file=sys.stderr)

    if args.preview is not None:
        save_static_png(grid, plan, args.preview, args.style,
                        title_prefix=args.title)

    if args.out is not None:
        animate(grid, plan, args.out, args.fps, args.every, args.style,
                not args.no_trail, args.rotate, title_prefix=args.title)
    elif args.preview is None:
        ap.error("either --out (gif) or --preview (png) is required")
    return 0


if __name__ == "__main__":
    sys.exit(main())

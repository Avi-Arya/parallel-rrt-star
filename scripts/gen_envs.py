#!/usr/bin/env python3
"""Generate the (only) two environments used in this project:

    envs/map3.txt     200x200 2D arm map with random 10x10 / 20x20 squares
    envs/maze3d.txt   40x40x40 3D voxel maze produced by a 3D recursive
                      backtracker over a 5x5x5-voxel cell grid.

Running this script is idempotent (given the same seed) and deterministic.
It is the only "generator" script the project ships; everything else in
scripts/ consumes these files.

    python3 scripts/gen_envs.py
    python3 scripts/gen_envs.py --seed 7
"""

from __future__ import annotations

import argparse
import pathlib
import random
import subprocess
import sys
from typing import List, Tuple

import numpy as np


# =========================================================================
# map3: 200x200 arm env, random squares
# =========================================================================

MAP3_SIZE      = 240
MAP3_MARGIN    = 6       # keep obstacles off the map edges
MAP3_N_XL      = 3       # 30x30 obstacles
MAP3_N_L       = 4       # 20x20 obstacles
MAP3_BASE_KEEPOUT_RADIUS = 45  # ~link_length; first segment has clear room
MAP3_MIN_SEPARATION      = 8   # min gap between obstacles (cells)
# arm parameters baked into envs/problems_map3.txt
MAP3_DOFS        = 6
MAP3_LINK_LENGTH = 40    # reach = DOFs * link = 240 (spans the whole map)


def gen_map3(seed: int, out_path: pathlib.Path) -> np.ndarray:
    """Return a (H, W) uint8 grid (1 = obstacle), and write it to disk.

    The arm base sits at (W/2, 0); the HW2 arm env treats cells outside
    the grid as invalid, so we don't need to paint an obstacle border.
    We only use a handful of large squares (20x20 / 30x30) on a 240x240
    map so the workspace is mostly open -- that gives the 6-DOF,
    link-length-15 arm (reach = 90) room for long, meandering trajectories
    around the obstacles rather than trivial swings through empty space.
    """
    rng = random.Random(seed)
    H = W = MAP3_SIZE
    grid = np.zeros((H, W), dtype=np.uint8)

    # Clear semicircle around the base so random arm configurations find
    # collision-free starts easily.
    base_x, base_y = W // 2, 0
    ys, xs = np.ogrid[:H, :W]
    keepout = (xs - base_x) ** 2 + (ys - base_y) ** 2 < MAP3_BASE_KEEPOUT_RADIUS ** 2

    def place_square(side: int) -> bool:
        """Place a side×side obstacle, enforcing a min gap to existing ones."""
        m = MAP3_MARGIN
        gap = MAP3_MIN_SEPARATION
        for _ in range(800):
            x = rng.randint(m, W - side - m)
            y = rng.randint(m, H - side - m)
            # dilate check: forbid overlap *and* a `gap`-sized buffer.
            y0 = max(0, y - gap); y1 = min(H, y + side + gap)
            x0 = max(0, x - gap); x1 = min(W, x + side + gap)
            if grid[y0:y1, x0:x1].any():
                continue
            if keepout[y:y + side, x:x + side].any():
                continue
            grid[y:y + side, x:x + side] = 1
            return True
        return False

    placed_xl = sum(place_square(30) for _ in range(MAP3_N_XL))
    placed_l  = sum(place_square(20) for _ in range(MAP3_N_L))
    print(f"[gen_envs] map3: placed {placed_xl}/{MAP3_N_XL} 30x30 and "
          f"{placed_l}/{MAP3_N_L} 20x20 squares  "
          f"({100.0*grid.mean():.1f}% occupied)", file=sys.stderr)

    # Write HW2-style header + grid.
    with out_path.open("w") as f:
        f.write(f"height {H}\n")
        f.write(f"width  {W}\n")
        for row in grid:
            f.write(" ".join(str(v) for v in row) + "\n")
    print(f"[gen_envs] wrote {out_path}", file=sys.stderr)
    return grid


# =========================================================================
# maze3d: 40x40x40 voxel maze via 3D recursive backtracker
# =========================================================================

MAZE3D_CELL_SIZE    = 6                                   # voxels per cell
MAZE3D_CELLS        = 5                                   # cells per axis
MAZE3D_WALL         = 1                                   # wall thickness
# Actual voxel grid: CELLS * CELL_SIZE + WALL  (walls on all faces).
MAZE3D_SIZE         = MAZE3D_CELLS * MAZE3D_CELL_SIZE + MAZE3D_WALL  # 31
# Padded with a solid outer shell for a clean bounding box.
MAZE3D_PAD          = 3                                   # solid border padding

# Neighbor cell deltas (6-connected).
NEIGHBOR_OFFSETS: Tuple[Tuple[int, int, int], ...] = (
    (+1, 0, 0), (-1, 0, 0),
    (0, +1, 0), (0, -1, 0),
    (0, 0, +1), (0, 0, -1),
)


def _carve_maze(rng: random.Random) -> List[List[Tuple[int, int, int, int]]]:
    """Run a 3D recursive backtracker on an NxNxN cell grid.

    Returns a list of edges (c1, c2) where each c = (cx, cy, cz);
    every returned edge indicates a wall that should be knocked down.
    """
    N = MAZE3D_CELLS
    visited = np.zeros((N, N, N), dtype=bool)
    edges: List[Tuple[Tuple[int, int, int], Tuple[int, int, int]]] = []

    start = (0, 0, 0)
    visited[start] = True
    stack: List[Tuple[int, int, int]] = [start]
    while stack:
        cx, cy, cz = stack[-1]
        neighbors: List[Tuple[int, int, int]] = []
        for dx, dy, dz in NEIGHBOR_OFFSETS:
            nx, ny, nz = cx + dx, cy + dy, cz + dz
            if (0 <= nx < N and 0 <= ny < N and 0 <= nz < N
                    and not visited[nx, ny, nz]):
                neighbors.append((nx, ny, nz))
        if not neighbors:
            stack.pop()
            continue
        nxt = rng.choice(neighbors)
        edges.append(((cx, cy, cz), nxt))
        visited[nxt] = True
        stack.append(nxt)
    return edges  # every cell gets visited, so we know the maze is connected


def gen_maze3d(seed: int, out_path: pathlib.Path) -> np.ndarray:
    """Produce a 3D voxel maze; return the (X, Y, Z) uint8 grid."""
    rng = random.Random(seed)

    # Build the maze in "inner" coordinates then pad for a solid border.
    N = MAZE3D_CELLS
    cs = MAZE3D_CELL_SIZE
    w  = MAZE3D_WALL
    inner = N * cs + w                  # 33 for default params

    # Start fully solid: every voxel is a wall. We carve cell interiors
    # plus one wall plane per maze edge. Layout convention: walls live on
    # every coordinate plane that is a multiple of cs; cells span
    #   interior = [w + cx*cs, w + cx*cs + (cs - w))  along each axis.
    g = np.ones((inner, inner, inner), dtype=np.uint8)
    for cx in range(N):
        for cy in range(N):
            for cz in range(N):
                x0 = w + cx * cs
                y0 = w + cy * cs
                z0 = w + cz * cs
                g[x0:x0 + cs - w, y0:y0 + cs - w, z0:z0 + cs - w] = 0

    # Knock down walls where the maze edges tell us to.
    edges = _carve_maze(rng)
    for (c1, c2) in edges:
        # Wall between c1 and c2 is the single voxel plane at the shared
        # face. Find axis of difference.
        axis = next(i for i in range(3) if c1[i] != c2[i])
        lo = min(c1[axis], c2[axis])
        # The wall plane separating cell lo and lo+1 is at
        #   coord = w + (lo + 1) * cs - w = (lo + 1) * cs ... actually at
        # coord = w + (lo + 1) * cs - w   which is (lo+1)*cs when w=1.
        # Easier: the shared face is at x = w + (lo + 1) * cs - 1, spanning
        # one voxel, and covers the overlapping y/z ranges of the two cells'
        # interiors.
        plane = w + (lo + 1) * cs - 1  # voxel index of the wall
        # Interior range of the cell along the other two axes.
        other_axes = [i for i in range(3) if i != axis]
        a1, a2 = other_axes
        lo1, lo2 = c1[a1], c1[a2]  # same as c2's since only `axis` differs
        lo1_v = w + lo1 * cs
        hi1_v = lo1_v + cs - w
        lo2_v = w + lo2 * cs
        hi2_v = lo2_v + cs - w

        sl = [slice(None)] * 3
        sl[axis] = slice(plane, plane + 1)
        sl[a1]   = slice(lo1_v, hi1_v)
        sl[a2]   = slice(lo2_v, hi2_v)
        g[tuple(sl)] = 0

    # Pad with a solid outer shell so the robot can never leave the maze.
    if MAZE3D_PAD > 0:
        pad = MAZE3D_PAD
        padded = np.ones((inner + 2 * pad,) * 3, dtype=np.uint8)
        padded[pad:pad + inner, pad:pad + inner, pad:pad + inner] = g
        g = padded

    X, Y, Z = g.shape
    # Write in our maze3d_environment.cpp format.
    with out_path.open("w") as f:
        f.write(f"xsize {X}\n")
        f.write(f"ysize {Y}\n")
        f.write(f"zsize {Z}\n")
        # row-major over (x, y, z)
        flat = g.reshape(-1)
        for i in range(0, flat.size, 80):
            f.write("".join(str(v) for v in flat[i:i + 80]) + "\n")
    occ = int(g.sum())
    print(f"[gen_envs] maze3d: {X}x{Y}x{Z} voxels, occupied {occ}/{X*Y*Z} "
          f"({100.0*occ/(X*Y*Z):.1f}%)", file=sys.stderr)
    print(f"[gen_envs] wrote {out_path}", file=sys.stderr)

    # Helpful start/goal suggestion: bottom-front-left cell and
    # top-back-right cell.
    def cell_center_world(cx: int, cy: int, cz: int) -> Tuple[float, float, float]:
        cx_v = MAZE3D_PAD + w + cx * cs + (cs - w) / 2.0
        cy_v = MAZE3D_PAD + w + cy * cs + (cs - w) / 2.0
        cz_v = MAZE3D_PAD + w + cz * cs + (cs - w) / 2.0
        return cx_v, cy_v, cz_v

    s = cell_center_world(0, 0, 0)
    gend = cell_center_world(N - 1, N - 1, N - 1)
    print(f"[gen_envs] suggested start cell center: "
          f"{s[0]:.1f},{s[1]:.1f},{s[2]:.1f}", file=sys.stderr)
    print(f"[gen_envs] suggested goal  cell center: "
          f"{gend[0]:.1f},{gend[1]:.1f},{gend[2]:.1f}", file=sys.stderr)
    return g


# =========================================================================
# previews
# =========================================================================

def save_map3_preview(grid: np.ndarray, out_path: pathlib.Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    H, W = grid.shape
    fig, ax = plt.subplots(figsize=(5.5, 5.5), dpi=130)
    ax.imshow(1 - grid, cmap="gray")
    ax.plot(W / 2, 0, "o", color="tab:green", ms=8, label="arm base")
    ax.set_xlim(-1, W); ax.set_ylim(H, -1)
    ax.set_aspect("equal")
    ax.set_title(f"map3 preview  ({W}x{H})")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    print(f"[gen_envs] wrote {out_path}", file=sys.stderr)
    plt.close(fig)


def save_maze3d_preview(grid: np.ndarray, out_path: pathlib.Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    X, Y, Z = grid.shape
    # 6 slices along z, evenly spaced, to show how the maze varies through
    # the volume.
    zs = np.linspace(3, Z - 4, 6).astype(int)
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.2), dpi=130)
    for ax, z in zip(axes.flatten(), zs):
        ax.imshow(1 - grid[:, :, z].T, cmap="gray", origin="lower")
        ax.set_title(f"z = {z}")
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_aspect("equal")
    fig.suptitle(f"maze3d preview  ({X}x{Y}x{Z})  — slices along z")
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    print(f"[gen_envs] wrote {out_path}", file=sys.stderr)
    plt.close(fig)


# =========================================================================
# CLI
# =========================================================================

def gen_problems(root: pathlib.Path, env: str, map_path: pathlib.Path,
                 n: int, seed: int, out_path: pathlib.Path,
                 dofs: int | None = None,
                 link_length: int | None = None) -> None:
    """Invoke the C++ --mode generate-pairs helper and wrap its output
    with a one-line metadata comment consumed by benchmark.py."""
    binary = root / "bin" / "rrt_star"
    if not binary.exists():
        print(f"[gen_envs] skipping {out_path}: binary {binary} not built",
              file=sys.stderr)
        return
    cmd = [str(binary), "--env", env, "--map", str(map_path),
           "--mode", "generate-pairs",
           "--num-pairs", str(n), "--seed", str(seed)]
    if env == "arm":
        assert dofs is not None and link_length is not None
        cmd += ["--dofs", str(dofs), "--link-length", str(link_length)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[gen_envs] generate-pairs FAILED for {env}:\n"
              f"  cmd: {' '.join(cmd)}\n"
              f"  stderr: {res.stderr.strip()}", file=sys.stderr)
        return
    # metadata header — keep the path project-relative so the file is
    # portable across checkouts.
    try:
        rel_map = map_path.resolve().relative_to(root)
    except ValueError:
        rel_map = map_path
    if env == "arm":
        header = (f"# env=arm map={rel_map} "
                  f"dofs={dofs} link_length={link_length}")
    else:
        header = f"# env={env} map={rel_map}"
    with out_path.open("w") as f:
        f.write(header + "\n")
        f.write(res.stdout)
    print(f"[gen_envs] wrote {out_path}  ({n} problems)", file=sys.stderr)


def main() -> int:
    root = pathlib.Path(__file__).resolve().parents[1]
    envs = root / "envs"
    envs.mkdir(exist_ok=True)

    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed-map3",   type=int, default=0)
    ap.add_argument("--seed-maze",   type=int, default=0)
    ap.add_argument("--seed-problems", type=int, default=123)
    ap.add_argument("--num-problems", type=int, default=8)
    ap.add_argument("--no-preview",  action="store_true")
    ap.add_argument("--no-problems", action="store_true",
                    help="skip calling bin/rrt_star --mode generate-pairs")
    args = ap.parse_args()

    m3_path = envs / "map3.txt"
    mz_path = envs / "maze3d.txt"
    m3 = gen_map3(args.seed_map3, m3_path)
    mz = gen_maze3d(args.seed_maze, mz_path)

    if not args.no_preview:
        save_map3_preview(m3, envs / "map3.preview.png")
        save_maze3d_preview(mz, envs / "maze3d.preview.png")

    if not args.no_problems:
        gen_problems(root, "arm",    m3_path, args.num_problems,
                     args.seed_problems, envs / "problems_map3.txt",
                     dofs=MAP3_DOFS, link_length=MAP3_LINK_LENGTH)
        gen_problems(root, "maze3d", mz_path, args.num_problems,
                     args.seed_problems, envs / "problems_maze3d.txt")

    return 0


if __name__ == "__main__":
    sys.exit(main())

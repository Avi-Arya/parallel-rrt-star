#!/usr/bin/env python3
"""Independent validator for 3D maze plan files.

Replicates the logic in src/maze3d_environment.cpp to provide a ground
truth check for plans produced by bin/rrt_star[_omp] on --env maze3d. A
plan is valid if:

  * every waypoint is inside the grid and in a free voxel
  * every pair of consecutive waypoints is densely collision-free when
    interpolated with step <= 0.5 voxel (matches kInterpStep in the C++
    environment).

Plan file format (written by main.cpp):

    <map_path>
    x1,y1,z1,
    x2,y2,z2,
    ...

Usage:
    python scripts/validate_plan_3d.py --plan plan.txt
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys

import numpy as np


INTERP_STEP = 0.5  # must match Maze3DEnvironment::kInterpStep


def load_map(path: pathlib.Path) -> np.ndarray:
    """Load a maze3d map into a (Z, Y, X) uint8 array."""
    with path.open("r") as f:
        header = {}
        for _ in range(3):
            line = f.readline()
            if not line:
                raise ValueError(f"Truncated header in {path}")
            key, val = line.split()
            header[key] = int(val)
        X, Y, Z = header["xsize"], header["ysize"], header["zsize"]
        remainder = f.read()
    chars = [c for c in remainder if c in "01"]
    expected = X * Y * Z
    if len(chars) != expected:
        raise ValueError(
            f"Expected {expected} voxel chars in {path}, got {len(chars)}")
    grid = np.fromiter((int(c) for c in chars), dtype=np.uint8, count=expected)
    grid = grid.reshape((Z, Y, X))
    return grid


def voxel_free(grid: np.ndarray, x: float, y: float, z: float) -> bool:
    Z, Y, X = grid.shape
    ix = int(math.floor(x))
    iy = int(math.floor(y))
    iz = int(math.floor(z))
    if ix < 0 or ix >= X or iy < 0 or iy >= Y or iz < 0 or iz >= Z:
        return False
    return grid[iz, iy, ix] == 0


def check_config(grid: np.ndarray, q: np.ndarray) -> tuple[bool, str]:
    if not voxel_free(grid, q[0], q[1], q[2]):
        return False, (f"config ({q[0]:.3f},{q[1]:.3f},{q[2]:.3f}) is "
                       f"out of bounds or in an obstacle")
    return True, ""


def check_edge(grid: np.ndarray, a: np.ndarray, b: np.ndarray
               ) -> tuple[bool, str]:
    d = float(np.linalg.norm(a - b))
    n = max(1, int(math.ceil(d / INTERP_STEP)))
    for i in range(n + 1):
        frac = i / n
        p = a + frac * (b - a)
        if not voxel_free(grid, p[0], p[1], p[2]):
            return False, (f"interp point {i}/{n} ({p[0]:.3f},{p[1]:.3f},"
                           f"{p[2]:.3f}) is out of bounds or in an obstacle")
    return True, ""


def parse_plan(path: pathlib.Path) -> tuple[pathlib.Path, np.ndarray]:
    with path.open("r") as f:
        lines = [ln.rstrip() for ln in f if ln.strip()]
    if not lines:
        raise ValueError(f"Plan file {path} is empty")
    raw = pathlib.Path(lines[0])
    if raw.is_absolute():
        map_path = raw
    else:
        # HW2-style plan files store a relative map path; search a few
        # plausible roots: CWD, the plan file's dir, and the project root.
        project_root = pathlib.Path(__file__).resolve().parents[1]
        candidates = [
            pathlib.Path.cwd() / raw,
            path.parent / raw,
            path.parent.parent / raw,
            project_root / raw,
        ]
        map_path = next((c for c in candidates if c.exists()), candidates[0])
    rows = []
    for ln in lines[1:]:
        parts = [p for p in ln.split(",") if p != ""]
        if len(parts) != 3:
            raise ValueError(
                f"Plan line has {len(parts)} fields, expected 3 (x,y,z): {ln!r}")
        rows.append([float(x) for x in parts])
    return map_path, np.asarray(rows, dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", required=True, type=pathlib.Path)
    ap.add_argument("--map",  type=pathlib.Path,
                    help="Override the map path embedded in the plan file.")
    ap.add_argument("--check-interp", action="store_true", default=True,
                    help="Also check every intermediate interp point (default).")
    ap.add_argument("--no-check-interp", action="store_false",
                    dest="check_interp")
    args = ap.parse_args()

    map_path, plan = parse_plan(args.plan)
    if args.map is not None:
        map_path = args.map
    print(f"[validate_plan_3d] map = {map_path}")
    print(f"[validate_plan_3d] plan waypoints = {len(plan)}")

    grid = load_map(map_path)
    Z, Y, X = grid.shape
    print(f"[validate_plan_3d] grid = {X}x{Y}x{Z}, "
          f"occupied = {int(grid.sum())}/{X*Y*Z}")

    fail = 0
    for i, q in enumerate(plan):
        ok, msg = check_config(grid, q)
        if not ok:
            fail += 1
            print(f"[validate_plan_3d] waypoint {i}: {msg}")

    if args.check_interp:
        for i in range(len(plan) - 1):
            ok, msg = check_edge(grid, plan[i], plan[i + 1])
            if not ok:
                fail += 1
                print(f"[validate_plan_3d] edge {i}->{i+1}: {msg}")

    # Plan density check: consecutive waypoints should be <= INTERP_STEP apart
    # (the plan is densified by the environment). Flag any big gaps.
    big_gaps = 0
    for i in range(len(plan) - 1):
        d = float(np.linalg.norm(plan[i + 1] - plan[i]))
        if d > INTERP_STEP + 1e-6:
            big_gaps += 1
    if big_gaps:
        print(f"[validate_plan_3d] warning: {big_gaps} consecutive waypoints "
              f"are farther than {INTERP_STEP} apart (plan not fully densified)")

    if fail == 0:
        print("[validate_plan_3d] OK: plan is collision-free.")
        return 0
    print(f"[validate_plan_3d] FAIL: {fail} collisions/out-of-bounds.")
    return 1


if __name__ == "__main__":
    sys.exit(main())

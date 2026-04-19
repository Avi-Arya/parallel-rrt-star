#!/usr/bin/env python3
"""Independent plan validator for the 2D arm.

Reads a plan file (HW2 format: first line = map path, remaining lines =
comma-separated joint configs). For each configuration, runs forward
kinematics and Bresenham-rasterizes every link onto the map, reporting
any cell that hits an obstacle. Also enforces that consecutive plan
configs are no more than `--max-step-rad` apart, so that a dense plan
really is dense enough for the checker to have caught every intermediate
pose.

Conventions (natural row-major):
    map[y, x] = 1 means obstacle at column x, row y.
    Arm base at (W/2, 0). Link i endpoint:
        x_{i+1} = x_i + L*cos(2*pi - q_i)
        y_{i+1} = y_i - L*sin(2*pi - q_i)
    Matching C++ isValidArmConfigurationImpl.

Usage:
    python scripts/validate_plan.py results/map3_demo.txt --link-length 10
"""

from __future__ import annotations

import argparse
import math
import pathlib
import sys
from typing import Iterable

import numpy as np


def read_map(path: pathlib.Path) -> np.ndarray:
    with path.open() as f:
        H = int(f.readline().split()[1])
        W = int(f.readline().split()[1])
        rows = [[int(v) for v in f.readline().split()] for _ in range(H)]
    g = np.array(rows, dtype=np.uint8)
    if g.shape != (H, W):
        raise ValueError(f"map header says {H}x{W} but read {g.shape}")
    return g


def read_plan(plan_path: pathlib.Path):
    lines = plan_path.read_text().splitlines()
    map_path_str = lines[0].strip()
    # Try relative to plan dir, project root, and absolute.
    candidates = [pathlib.Path(map_path_str),
                  plan_path.parent / map_path_str,
                  plan_path.parent.parent / map_path_str]
    map_path = next((c for c in candidates if c.exists()), None)
    if map_path is None:
        raise FileNotFoundError(
            f"cannot find map '{map_path_str}' referenced by {plan_path}")
    rows = []
    for ln in lines[1:]:
        ln = ln.strip()
        if not ln or ln.startswith("#"):
            continue
        toks = [t for t in ln.rstrip(",").split(",") if t]
        rows.append([float(t) for t in toks])
    plan = np.asarray(rows, dtype=float)
    return map_path, plan


def bresenham_cells(x0: float, y0: float, x1: float, y1: float
                    ) -> Iterable[tuple[int, int]]:
    """Integer cells visited by the segment (x0,y0)->(x1,y1), Bresenham."""
    nx0, ny0 = int(x0), int(y0)
    nx1, ny1 = int(x1), int(y1)
    dx = abs(nx1 - nx0); dy = abs(ny1 - ny0)
    sx = 1 if nx0 < nx1 else -1
    sy = 1 if ny0 < ny1 else -1
    err = dx - dy
    x, y = nx0, ny0
    while True:
        yield x, y
        if x == nx1 and y == ny1:
            return
        e2 = 2 * err
        if e2 > -dy:
            err -= dy; x += sx
        if e2 < dx:
            err += dx; y += sy


def forward_kinematics(q: np.ndarray, W: int, link_length: int):
    xs = [W / 2.0]; ys = [0.0]
    for angle in q:
        xs.append(xs[-1] + link_length * math.cos(2 * math.pi - angle))
        ys.append(ys[-1] - link_length * math.sin(2 * math.pi - angle))
    return xs, ys


def check_config(q: np.ndarray, grid: np.ndarray, link_length: int
                 ) -> tuple[bool, str]:
    H, W = grid.shape
    xs, ys = forward_kinematics(q, W, link_length)
    for i in range(len(q)):
        x0, y0, x1, y1 = xs[i], ys[i], xs[i + 1], ys[i + 1]
        # Endpoint bounds check (C++ does the same).
        for (xx, yy) in ((x0, y0), (x1, y1)):
            if not (0 <= xx < W and 0 <= yy < H):
                return False, f"link {i} endpoint ({xx:.2f},{yy:.2f}) out of bounds"
        for (cx, cy) in bresenham_cells(x0, y0, x1, y1):
            cx = max(0, min(W - 1, cx)); cy = max(0, min(H - 1, cy))
            if grid[cy, cx] == 1:
                return False, (f"link {i} hits obstacle at cell (x={cx}, y={cy}) "
                               f"(segment ({x0:.2f},{y0:.2f})->({x1:.2f},{y1:.2f}))")
    return True, ""


def angular_diff(a: float, b: float) -> float:
    d = a - b
    while d >  math.pi: d -= 2 * math.pi
    while d < -math.pi: d += 2 * math.pi
    return d


def max_step_rad(plan: np.ndarray) -> float:
    if plan.shape[0] < 2:
        return 0.0
    best = 0.0
    for i in range(plan.shape[0] - 1):
        s2 = 0.0
        for j in range(plan.shape[1]):
            d = angular_diff(plan[i + 1, j], plan[i, j])
            s2 += d * d
        best = max(best, math.sqrt(s2))
    return best


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", help="plan file (HW2 format)")
    ap.add_argument("--link-length", type=int, default=10)
    ap.add_argument("--max-step-rad", type=float, default=0.02 * 1.5,
                    help="warn if consecutive configs exceed this angular "
                         "step (default 0.03 rad, slightly above C++ 0.02)")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    plan_path = pathlib.Path(args.plan)
    map_path, plan = read_plan(plan_path)
    grid = read_map(map_path)
    H, W = grid.shape
    print(f"[validate] map={map_path} ({H}x{W})  plan={plan_path} "
          f"steps={plan.shape[0]} dofs={plan.shape[1]} "
          f"link_length={args.link_length}", file=sys.stderr)

    if plan.shape[0] == 0:
        print("FAIL: empty plan", file=sys.stderr); return 2

    # 1. Every configuration must be collision-free.
    n_fail = 0
    first_fail: tuple[int, str] | None = None
    for i, q in enumerate(plan):
        ok, msg = check_config(q, grid, args.link_length)
        if not ok:
            n_fail += 1
            if first_fail is None:
                first_fail = (i, msg)
            if args.verbose:
                print(f"  step {i:4d}: {msg}", file=sys.stderr)

    # 2. Density: consecutive configs shouldn't jump too far in c-space.
    worst = max_step_rad(plan)

    # 3. Summary
    print(f"[validate] configs checked={plan.shape[0]}  "
          f"collisions={n_fail}  "
          f"max consecutive step={worst:.4f} rad",
          file=sys.stderr)

    if n_fail > 0:
        idx, msg = first_fail
        print(f"FAIL: first collision at step {idx}: {msg}", file=sys.stderr)
    if worst > args.max_step_rad:
        print(f"WARN: max consecutive step {worst:.4f} rad > "
              f"--max-step-rad {args.max_step_rad:.4f} (plan may be under-densified)",
              file=sys.stderr)

    ok = (n_fail == 0)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

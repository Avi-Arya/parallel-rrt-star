#!/usr/bin/env python3
"""Render a GIF of the 2D arm executing a planned trajectory.

Input is the HW2-compatible plan file written by main.cpp:
    line 1:  path to the map file (relative to where viz is run)
    line N:  q0,q1,...,qD,   (trailing comma, HW2 convention)

Conventions used here (simpler than HW2's visualizer.py):
    - Map loaded as (H, W) numpy array; imshow with origin='upper'.
    - Arm base at (W/2, 0); link length 10 cells.
    - Link endpoint i: x_{i+1} = x_i + L*cos(q_i), y_{i+1} = y_i + L*sin(q_i).
    - This matches the C++ kinematics in ArmEnvironment (after accounting
      for the 2*pi - angle convention, which is equivalent).

Usage:
    python scripts/viz_arm.py results/map3_demo.txt \\
        --out results/map3_demo.gif --fps 12 --trail
"""

from __future__ import annotations

import argparse
import pathlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter


DEFAULT_LINK_LENGTH = 10  # matches C++ ArmEnvironment default.


def read_map(path: pathlib.Path) -> np.ndarray:
    """Parse HW2-format map into a (H, W) uint8 array (1=obstacle)."""
    with path.open() as f:
        H = int(f.readline().split()[1])
        W = int(f.readline().split()[1])
        rows = []
        for _ in range(H):
            rows.append([int(v) for v in f.readline().split()])
    g = np.array(rows, dtype=np.uint8)
    if g.shape != (H, W):
        raise ValueError(f"map size mismatch: header says {H}x{W} but got {g.shape}")
    return g


def read_plan(plan_path: pathlib.Path) -> tuple[pathlib.Path, np.ndarray]:
    """Return (map_path, plan) where plan is (T, D) of joint angles."""
    lines = plan_path.read_text().splitlines()
    if not lines:
        raise ValueError(f"empty plan: {plan_path}")
    map_path_str = lines[0].strip()
    # map path is usually relative to the binary's cwd when it wrote the plan;
    # try a few fallbacks for robustness.
    candidates = [
        pathlib.Path(map_path_str),
        plan_path.parent / map_path_str,
        plan_path.parent.parent / map_path_str,
    ]
    map_path = None
    for c in candidates:
        if c.exists():
            map_path = c
            break
    if map_path is None:
        raise FileNotFoundError(
            f"map file '{map_path_str}' from plan header not found "
            f"(tried: {[str(c) for c in candidates]})")

    rows = []
    for ln in lines[1:]:
        ln = ln.strip()
        if not ln:
            continue
        # drop trailing comma, then split
        toks = [t for t in ln.rstrip(",").split(",") if t]
        rows.append([float(t) for t in toks])
    if not rows:
        raise ValueError(f"plan has no configurations: {plan_path}")
    plan = np.asarray(rows, dtype=float)
    return map_path, plan


def forward_kinematics(q: np.ndarray, W: int,
                       link: float = DEFAULT_LINK_LENGTH
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Return arrays (xs, ys) of length D+1 including the base.

    Matches the C++ ArmEnvironment::isValidArmConfigurationImpl formulas:
        x_{i+1} = x_i + L * cos(2*pi - q_i)
        y_{i+1} = y_i - L * sin(2*pi - q_i)
    which is equivalent to (cos(-q), -sin(-q)) = (cos q, sin q), yielding
    the simpler form used below.
    """
    xs = [W / 2.0]
    ys = [0.0]
    for angle in q:
        xs.append(xs[-1] + link * np.cos(angle))
        ys.append(ys[-1] + link * np.sin(angle))
    return np.asarray(xs), np.asarray(ys)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("plan", help="path to plan file (HW2 format)")
    ap.add_argument("--out", default=None,
                    help="output GIF path (default: <plan>.gif)")
    ap.add_argument("--link-length", type=int, default=DEFAULT_LINK_LENGTH,
                    help=f"arm link length in cells (default: {DEFAULT_LINK_LENGTH})")
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--dpi", type=int, default=120)
    ap.add_argument("--trail", action="store_true",
                    help="draw the end-effector trail")
    ap.add_argument("--every", type=int, default=1,
                    help="subsample the plan by taking every Nth step "
                         "(speeds up rendering; default: 1)")
    ap.add_argument("--title", default=None,
                    help="title string (default: plan filename)")
    args = ap.parse_args()

    plan_path = pathlib.Path(args.plan)
    map_path, plan = read_plan(plan_path)
    grid = read_map(map_path)
    H, W = grid.shape

    if args.every > 1:
        plan = plan[::args.every]
    T = plan.shape[0]

    out_path = pathlib.Path(args.out) if args.out else plan_path.with_suffix(".gif")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[viz_arm] map={map_path} ({H}x{W})  plan={plan_path} "
          f"({T} frames after every={args.every})", file=sys.stderr)

    # Precompute all end-effector positions for the trail.
    ee_xs = np.empty(T); ee_ys = np.empty(T)
    for i in range(T):
        xs, ys = forward_kinematics(plan[i], W, link=args.link_length)
        ee_xs[i] = xs[-1]; ee_ys[i] = ys[-1]

    # Static figure background.
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.imshow(1 - grid, cmap="gray", zorder=0)
    ax.set_xlim(-1, W); ax.set_ylim(H, -1)
    ax.set_aspect("equal")
    ax.set_xlabel("x"); ax.set_ylabel("y")
    title_text = args.title or plan_path.name
    suptitle = ax.set_title(f"{title_text}   step 0/{T - 1}")

    # Ghost start/goal poses (drawn once underneath).
    xs_s, ys_s = forward_kinematics(plan[0],  W, link=args.link_length)
    xs_g, ys_g = forward_kinematics(plan[-1], W, link=args.link_length)
    ax.plot(xs_s, ys_s, color="tab:green", lw=2, alpha=0.25, label="start")
    ax.plot(xs_g, ys_g, color="tab:red",   lw=2, alpha=0.25, label="goal")
    ax.plot(xs_s[-1], ys_s[-1], "o", color="tab:green", ms=5, alpha=0.35)
    ax.plot(xs_g[-1], ys_g[-1], "o", color="tab:red",   ms=5, alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)

    # Dynamic artists updated per frame.
    arm_line,  = ax.plot([], [], color="tab:blue",   lw=3, zorder=3)
    joints,    = ax.plot([], [], "o", color="tab:blue", ms=5, zorder=4)
    base_dot,  = ax.plot([W / 2], [0], "o", color="black", ms=7, zorder=5)
    ee_dot,    = ax.plot([], [], "o", color="tab:orange", ms=7, zorder=5)
    if args.trail:
        trail_line, = ax.plot([], [], color="tab:orange", lw=1.0,
                              alpha=0.7, zorder=2)
    else:
        trail_line = None

    def update(i: int):
        xs, ys = forward_kinematics(plan[i], W, link=args.link_length)
        arm_line.set_data(xs, ys)
        joints.set_data(xs[1:-1], ys[1:-1])
        ee_dot.set_data([xs[-1]], [ys[-1]])
        if trail_line is not None:
            trail_line.set_data(ee_xs[: i + 1], ee_ys[: i + 1])
        suptitle.set_text(f"{title_text}   step {i}/{T - 1}")
        artists = [arm_line, joints, ee_dot, base_dot, suptitle]
        if trail_line is not None:
            artists.append(trail_line)
        return artists

    ani = FuncAnimation(fig, update, frames=T, interval=1000 // args.fps,
                        blit=False, repeat=False)
    ani.save(str(out_path), writer=PillowWriter(fps=args.fps), dpi=args.dpi)
    plt.close(fig)
    print(f"[viz_arm] wrote {out_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

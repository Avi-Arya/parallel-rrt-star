#!/usr/bin/env python3
"""One-shot: plan a problem, validate, and render a labeled demo GIF.

Picks a (start, goal) pair from a problems file, invokes the chosen
planner with the appropriate env-specific defaults, and runs viz_arm or
viz_maze3d to produce a GIF whose title annotates the planner variant,
thread count, path cost, and planning time. Perfect for side-by-side
seq vs. parallel slide comparisons.

Example:
    # sequential arm demo
    python scripts/render_demo.py \\
        --problems envs/problems_map3.txt --index 0 \\
        --planner sequential --max-time 3.0 \\
        --out-stem results/demos/map3_seq

    # 8-thread parallel arm demo on the same problem
    python scripts/render_demo.py \\
        --problems envs/problems_map3.txt --index 0 \\
        --planner batch_omp --threads 8 --max-time 3.0 \\
        --out-stem results/demos/map3_omp_t8
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys


def project_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[1]


def read_problems(path: pathlib.Path) -> tuple[dict, list[tuple[str, str]]]:
    meta: dict = {"env": "arm", "map": None, "dofs": 5, "link_length": 10}
    pairs: list[tuple[str, str]] = []
    for ln in path.read_text().splitlines():
        if ln.startswith("#"):
            for tok in ln.split():
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    if k in ("dofs", "link_length"):
                        try:
                            meta[k] = int(v)
                        except ValueError:
                            pass
                    else:
                        meta[k] = v
            continue
        if "|" in ln:
            s, g = ln.split("|", 1)
            pairs.append((s.strip(), g.strip()))
    return meta, pairs


def parse_planner_summary(stdout: str) -> dict:
    """Pull TIME_S / PATH_COST / PLAN_LENGTH / VERTICES_GENERATED from
    the planner's HW2-compatible stdout."""
    keys = ["VERTICES_GENERATED", "SUCCESS", "ITERATIONS", "TIME_S",
            "PATH_COST", "PLAN_LENGTH", "TIME_TO_FIRST_SOLUTION_S"]
    out = {}
    for k in keys:
        m = re.search(rf"^{k}:\s*(\S+)", stdout, flags=re.MULTILINE)
        if m:
            try:
                out[k] = float(m.group(1))
            except ValueError:
                out[k] = m.group(1)
    return out


def main() -> int:
    root = project_root()
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--problems", required=True, type=pathlib.Path)
    ap.add_argument("--index",    type=int, default=0,
                    help="which (start, goal) pair to use (0-based).")
    ap.add_argument("--planner",  default="sequential",
                    choices=["sequential", "batch_omp"])
    ap.add_argument("--threads",  type=int, default=8,
                    help="OpenMP threads (batch_omp only).")
    ap.add_argument("--batch-size", type=int, default=64,
                    help="batch size (batch_omp only).")
    ap.add_argument("--max-time", type=float, default=3.0)
    ap.add_argument("--max-iters", type=int, default=500000)
    ap.add_argument("--seed",     type=int, default=42)
    ap.add_argument("--eps",      type=float, default=None,
                    help="override eps (default: 0.5 arm / 3.0 maze3d)")
    ap.add_argument("--max-near-radius", type=float, default=None,
                    help="override near-ball cap (default: 1.5 arm / 8.0 maze3d)")
    ap.add_argument("--out-stem", required=True,
                    help="Output path stem. Writes <stem>.txt (plan), "
                         "<stem>.gif (animation), <stem>.png (preview).")
    ap.add_argument("--fps",  type=int, default=15)
    ap.add_argument("--every",type=int, default=1)
    ap.add_argument("--style",choices=["scatter", "voxels"], default="scatter",
                    help="maze3d rendering style (default: scatter).")
    ap.add_argument("--no-render", action="store_true",
                    help="Skip visualization; just plan.")
    ap.add_argument("--bin-dir", default=None,
                    help="bin/ directory override (default: project/bin)")
    args = ap.parse_args()

    bin_dir = pathlib.Path(args.bin_dir) if args.bin_dir else (root / "bin")
    bin_seq = bin_dir / "rrt_star"
    bin_omp = bin_dir / "rrt_star_omp"
    binary  = bin_omp if args.planner == "batch_omp" else bin_seq
    if not binary.exists():
        print(f"[render_demo] missing binary {binary}; run 'make'",
              file=sys.stderr)
        return 1

    meta, pairs = read_problems(args.problems)
    if not pairs:
        print(f"[render_demo] no problems in {args.problems}", file=sys.stderr)
        return 1
    if args.index < 0 or args.index >= len(pairs):
        print(f"[render_demo] --index {args.index} out of range 0..{len(pairs)-1}",
              file=sys.stderr)
        return 1
    start, goal = pairs[args.index]
    env_kind = meta.get("env", "arm")
    map_path = meta.get("map", "map.txt")

    # Env-specific defaults
    eps = (args.eps if args.eps is not None
           else (3.0 if env_kind == "maze3d" else 0.5))
    max_near = (args.max_near_radius if args.max_near_radius is not None
                else (8.0 if env_kind == "maze3d" else 1.5))

    out_stem = pathlib.Path(args.out_stem)
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    plan_path = out_stem.with_suffix(".txt")

    # --- 1) plan ------------------------------------------------------
    cmd = [
        str(binary),
        "--env", env_kind, "--map", map_path,
        "--start", start, "--goal", goal,
        "--planner", args.planner,
        "--eps", str(eps),
        "--max-near-radius", str(max_near),
        "--max-time", str(args.max_time),
        "--max-iters", str(args.max_iters),
        "--seed", str(args.seed),
        "--output", str(plan_path),
    ]
    if env_kind == "arm":
        cmd += ["--dofs", str(meta.get("dofs", 5)),
                "--link-length", str(meta.get("link_length", 10))]
    if args.planner == "batch_omp":
        cmd += ["--threads", str(args.threads),
                "--batch-size", str(args.batch_size),
                "--intra-batch-rewire", "on"]
    print(f"[render_demo] planning ({env_kind}, {args.planner}"
          + (f", t={args.threads}" if args.planner == "batch_omp" else "")
          + f")  problem {args.index} in {args.problems.name}",
          file=sys.stderr)
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print(f"[render_demo] planner failed (rc={res.returncode})",
              file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        return res.returncode
    summary = parse_planner_summary(res.stdout)
    print(f"[render_demo] success={int(summary.get('SUCCESS', 0))}  "
          f"time={summary.get('TIME_S', -1):.3f}s  "
          f"cost={summary.get('PATH_COST', -1):.3f}  "
          f"vertices={int(summary.get('VERTICES_GENERATED', 0))}  "
          f"ttfs={summary.get('TIME_TO_FIRST_SOLUTION_S', -1):.3f}s",
          file=sys.stderr)

    # --- 2) build a descriptive title --------------------------------
    if args.planner == "sequential":
        planner_desc = "sequential"
    else:
        planner_desc = f"batch_omp  t={args.threads}  b={args.batch_size}"
    cost = summary.get("PATH_COST", None)
    ttfs = summary.get("TIME_TO_FIRST_SOLUTION_S", None)
    parts = [planner_desc]
    if cost is not None: parts.append(f"cost={cost:.2f}")
    if ttfs is not None: parts.append(f"ttfs={ttfs:.3f}s")
    title = "  ".join(parts)

    if args.no_render:
        return 0

    # --- 3) render ---------------------------------------------------
    gif_path = out_stem.with_suffix(".gif")
    png_path = out_stem.with_suffix(".png")
    if env_kind == "arm":
        viz_cmd = [
            "python3", str(root / "scripts" / "viz_arm.py"), str(plan_path),
            "--out", str(gif_path),
            "--link-length", str(meta.get("link_length", 10)),
            "--fps", str(args.fps),
            "--every", str(args.every),
            "--trail",
            "--title", title,
        ]
    else:
        viz_cmd = [
            "python3", str(root / "scripts" / "viz_maze3d.py"),
            "--plan", str(plan_path),
            "--out",  str(gif_path),
            "--preview", str(png_path),
            "--fps", str(args.fps),
            "--every", str(args.every),
            "--style", args.style,
            "--title", title,
        ]
    print(f"[render_demo] rendering {gif_path}", file=sys.stderr)
    res = subprocess.run(viz_cmd)
    return res.returncode


if __name__ == "__main__":
    sys.exit(main())

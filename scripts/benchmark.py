#!/usr/bin/env python3
"""Run a full benchmark matrix and collect metrics.

Sweeps (problem x planner-config x replicate-seed), invoking the C++
binary with --metrics-csv pointing at a shared file. Each run also dumps
a per-run JSON so plot_results.py can pull phase breakdowns and anytime
cost traces.

The planner matrix is defined inline in `PLANNERS` below; tweak it to
taste. Keep entries short -- a run is one process invocation.

Example:
    python scripts/benchmark.py \\
        --problems envs/problems_map2.txt \\
        --max-time 3.0 --replicates 3 --seed-base 1000 \\
        --out-dir results/bench_map2
"""

from __future__ import annotations

import argparse
import pathlib
import subprocess
import sys
import time
from dataclasses import dataclass


# ---- planner matrix -----------------------------------------------------

@dataclass
class PlannerSpec:
    tag: str           # short identifier used in filenames / CSV rows
    planner: str       # --planner value
    binary: str        # "seq" or "omp" (selects which binary to call)
    threads: int = 1
    batch_size: int = 32
    intra_batch_rewire: str = "on"   # "on"/"off"


PLANNERS = [
    PlannerSpec(tag="seq",             planner="sequential", binary="seq"),
    PlannerSpec(tag="omp_b32_t1",      planner="batch_omp",  binary="omp",
                threads=1, batch_size=32, intra_batch_rewire="on"),
    PlannerSpec(tag="omp_b32_t2",      planner="batch_omp",  binary="omp",
                threads=2, batch_size=32, intra_batch_rewire="on"),
    PlannerSpec(tag="omp_b32_t4",      planner="batch_omp",  binary="omp",
                threads=4, batch_size=32, intra_batch_rewire="on"),
    PlannerSpec(tag="omp_b32_t8",      planner="batch_omp",  binary="omp",
                threads=8, batch_size=32, intra_batch_rewire="on"),
    PlannerSpec(tag="omp_b32_t8_norew",planner="batch_omp",  binary="omp",
                threads=8, batch_size=32, intra_batch_rewire="off"),
]


# ---- helpers ------------------------------------------------------------

def project_root() -> pathlib.Path:
    return pathlib.Path(__file__).resolve().parents[1]


def read_problems(path: pathlib.Path):
    pairs: list[tuple[str, str]] = []
    meta_env: str | None = None
    meta_map: str | None = None
    meta_link: int | None = None
    meta_dofs: int | None = None
    for ln in path.read_text().splitlines():
        if ln.startswith("#"):
            for tok in ln.split():
                if tok.startswith("env="):
                    meta_env = tok.split("=", 1)[1]
                elif tok.startswith("map="):
                    meta_map = tok.split("=", 1)[1]
                elif tok.startswith("link_length="):
                    meta_link = int(tok.split("=", 1)[1])
                elif tok.startswith("dofs="):
                    meta_dofs = int(tok.split("=", 1)[1])
            continue
        if "|" not in ln:
            continue
        s, g = ln.split("|", 1)
        pairs.append((s.strip(), g.strip()))
    return pairs, meta_env, meta_map, meta_link, meta_dofs


def run_one(bin_path: pathlib.Path, env_kind: str, map_path: str,
            dofs: int, link_length: int,
            start: str, goal: str, spec: PlannerSpec, seed: int,
            max_time: float, max_iters: int,
            eps: float, max_near_radius: float,
            out_dir: pathlib.Path, tag: str,
            csv_path: pathlib.Path) -> dict:
    json_path = out_dir / "json" / f"{tag}.json"
    plan_path = out_dir / "plans" / f"{tag}.txt"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.parent.mkdir(parents=True, exist_ok=True)

    cmd = [
        str(bin_path),
        "--env", env_kind, "--map", map_path,
        "--start", start, "--goal", goal,
        "--planner", spec.planner,
        "--eps", str(eps),
        "--max-near-radius", str(max_near_radius),
        "--max-time", str(max_time),
        "--max-iters", str(max_iters),
        "--seed", str(seed),
        "--output", str(plan_path),
        "--metrics-json", str(json_path),
        "--metrics-csv", str(csv_path),
    ]
    # Arm-only knobs.
    if env_kind == "arm":
        cmd += ["--dofs", str(dofs), "--link-length", str(link_length)]
    if spec.planner == "batch_omp":
        cmd += [
            "--threads", str(spec.threads),
            "--batch-size", str(spec.batch_size),
            "--intra-batch-rewire", spec.intra_batch_rewire,
        ]

    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True)
    wall_outer = time.perf_counter() - t0
    return {
        "cmd": cmd,
        "returncode": res.returncode,
        "stdout": res.stdout,
        "stderr": res.stderr,
        "wall_outer": wall_outer,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", required=True,
                    help="path to a problems file written by gen_problems.py")
    ap.add_argument("--env", default=None, choices=["arm", "maze3d"],
                    help="environment kind (default: read from problems file meta)")
    ap.add_argument("--dofs", type=int, default=None,
                    help="DOFs (default: read from problems file meta; arm only)")
    ap.add_argument("--link-length", type=int, default=None,
                    help="link length (default: read from problems file meta; arm only)")
    ap.add_argument("--eps", type=float, default=None,
                    help="RRT* step size (default: 0.5 arm / 3.0 maze3d)")
    ap.add_argument("--max-near-radius", type=float, default=None,
                    help="Near-ball radius cap (default: 1.5 arm / 8.0 maze3d)")
    ap.add_argument("--max-time", type=float, default=3.0,
                    help="wall-time budget per run (seconds)")
    ap.add_argument("--max-iters", type=int, default=500000,
                    help="iteration budget per run (candidates)")
    ap.add_argument("--replicates", type=int, default=3)
    ap.add_argument("--seed-base", type=int, default=1000)
    ap.add_argument("--out-dir", default="results/bench",
                    help="output directory (CSVs + per-run JSONs)")
    ap.add_argument("--bin-seq", default=None)
    ap.add_argument("--bin-omp", default=None)
    args = ap.parse_args()

    root = project_root()
    bin_seq = pathlib.Path(args.bin_seq or (root / "bin" / "rrt_star"))
    bin_omp = pathlib.Path(args.bin_omp or (root / "bin" / "rrt_star_omp"))
    if not bin_seq.exists():
        print(f"[benchmark] missing {bin_seq}; run 'make'", file=sys.stderr); return 1
    if not bin_omp.exists():
        print(f"[benchmark] missing {bin_omp}; run 'make'", file=sys.stderr); return 1

    problems, meta_env, meta_map, meta_link, meta_dofs = read_problems(
        pathlib.Path(args.problems))
    if not problems:
        print(f"[benchmark] no problems found in {args.problems}", file=sys.stderr)
        return 1
    env_kind = args.env or (meta_env or "arm")
    map_path = meta_map or "map.txt"
    dofs = args.dofs if args.dofs is not None else (meta_dofs or 5)
    link_length = args.link_length if args.link_length is not None else (meta_link or 10)
    # Sensible defaults per environment.
    eps = args.eps if args.eps is not None else (3.0 if env_kind == "maze3d" else 0.5)
    max_near_r = (args.max_near_radius if args.max_near_radius is not None
                  else (8.0 if env_kind == "maze3d" else 1.5))
    print(f"[benchmark] loaded {len(problems)} problems from {args.problems}  "
          f"(env={env_kind} map={map_path} dofs={dofs} link={link_length} "
          f"eps={eps} max_near_radius={max_near_r})", file=sys.stderr)

    out_dir = pathlib.Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "runs.csv"
    if csv_path.exists():
        csv_path.unlink()  # start fresh each invocation

    total = len(problems) * len(PLANNERS) * args.replicates
    done = 0
    n_fail = 0
    t_bench0 = time.perf_counter()
    for p_idx, (start, goal) in enumerate(problems):
        for spec in PLANNERS:
            binpath = bin_omp if spec.binary == "omp" else bin_seq
            for r in range(args.replicates):
                seed = args.seed_base + r * 1000 + p_idx
                tag = f"p{p_idx:02d}_{spec.tag}_r{r}"
                out = run_one(binpath, env_kind, map_path, dofs, link_length,
                              start, goal, spec, seed,
                              args.max_time, args.max_iters,
                              eps, max_near_r,
                              out_dir, tag, csv_path)
                done += 1
                ok = (out["returncode"] == 0)
                if not ok:
                    n_fail += 1
                elapsed = time.perf_counter() - t_bench0
                print(f"[{done:3d}/{total}] {tag:28s}  "
                      f"rc={out['returncode']}  "
                      f"outer={out['wall_outer']:.2f}s  "
                      f"(total elapsed {elapsed:.1f}s)",
                      file=sys.stderr)
                if not ok:
                    tail = (out["stderr"] or out["stdout"]).splitlines()[-3:]
                    for t in tail:
                        print(f"    | {t}", file=sys.stderr)

    print(f"[benchmark] done: {done} runs, {n_fail} failures, "
          f"CSV: {csv_path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

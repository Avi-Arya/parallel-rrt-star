#!/usr/bin/env python3
"""Presentation demo: sparse arm map, seq vs. parallel RRT*, side-by-side.

One-shot demo script for live presentations. It:

    1. Generates a fresh, sparse 240x240 map3-style arm environment.
    2. Produces candidate (start, goal) pairs and picks a "hard enough"
       one via a quick screening pass.
    3. Runs the sequential RRT* planner and the OpenMP parallel RRT*
       planner (t=8, b=64) on the SAME problem.
    4. Prints a clearly formatted headline table: total wall time,
       time-to-first-solution, path cost, vertices.
    5. Renders two GIFs side-by-side-ready in results/demo/.

Designed to finish in under 60 seconds on an 8-core laptop.

    python3 scripts/demo.py                 # fresh random map each run
    python3 scripts/demo.py --seed 7        # reproducible
    python3 scripts/demo.py --no-render     # skip GIFs (just numbers)
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import time
from typing import List, Tuple

ROOT    = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from gen_envs import (  # noqa: E402
    gen_map3,
    save_map3_preview,
    MAP3_DOFS,
    MAP3_LINK_LENGTH,
)


# -- planner invocation ----------------------------------------------------

def parse_summary(stdout: str) -> dict:
    keys = ["SUCCESS", "VERTICES_GENERATED", "ITERATIONS", "TIME_S",
            "PATH_COST", "PLAN_LENGTH", "TIME_TO_FIRST_SOLUTION_S"]
    out: dict = {}
    for k in keys:
        m = re.search(rf"^{k}:\s*(\S+)", stdout, flags=re.MULTILINE)
        if m:
            try:
                out[k] = float(m.group(1))
            except ValueError:
                out[k] = m.group(1)
    return out


def run_planner(binary: pathlib.Path, map_path: pathlib.Path,
                start: str, goal: str, *, planner: str,
                threads: int, batch: int, max_time: float, seed: int,
                plan_out: pathlib.Path,
                tolerate_failure: bool = False) -> dict:
    """Invoke the C++ planner; return the parsed summary.

    If ``tolerate_failure`` is True, a non-zero exit (e.g. the planner
    didn't find any solution within the budget) is reported as an
    unsuccessful summary rather than aborting.
    """
    cmd = [
        str(binary),
        "--env", "arm", "--map", str(map_path),
        "--dofs", str(MAP3_DOFS), "--link-length", str(MAP3_LINK_LENGTH),
        "--start", start, "--goal", goal,
        "--planner", planner,
        "--eps", "0.5", "--max-near-radius", "1.5",
        "--max-time", str(max_time), "--max-iters", "500000",
        "--seed", str(seed),
        "--output", str(plan_out),
    ]
    if planner == "batch_omp":
        cmd += ["--threads", str(threads),
                "--batch-size", str(batch),
                "--intra-batch-rewire", "on"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0 and not tolerate_failure:
        print(f"[demo] planner FAILED (rc={res.returncode})", file=sys.stderr)
        print(res.stderr, file=sys.stderr)
        sys.exit(res.returncode)
    return parse_summary(res.stdout)


# -- problem selection -----------------------------------------------------

def generate_candidates(bin_seq: pathlib.Path, map_path: pathlib.Path,
                        n: int, seed: int) -> List[Tuple[str, str]]:
    res = subprocess.run(
        [str(bin_seq), "--env", "arm", "--map", str(map_path),
         "--dofs", str(MAP3_DOFS), "--link-length", str(MAP3_LINK_LENGTH),
         "--mode", "generate-pairs",
         "--num-pairs", str(n), "--seed", str(seed)],
        capture_output=True, text=True, check=True)
    pairs: List[Tuple[str, str]] = []
    for ln in res.stdout.splitlines():
        if "|" in ln and not ln.startswith("#"):
            s, g = ln.split("|", 1)
            pairs.append((s.strip(), g.strip()))
    return pairs


def pick_interesting_problem(bin_seq: pathlib.Path, map_path: pathlib.Path,
                             pairs: List[Tuple[str, str]], seed: int,
                             screen_budget: float = 0.4
                             ) -> Tuple[int, float]:
    """Short-budget seq screen; pick the hardest candidate.

    A candidate that FAILS to solve within the screen budget is treated
    as "infinitely hard" -- those are the best demos, since parallel's
    edge is most visible when sequential struggles. Among candidates
    that DO solve, we pick the one with the highest TTFS.
    """
    best_idx = 0
    best_score = -1.0          # +inf for timeouts, else TTFS
    best_ttfs_display = -1.0   # what to show in the banner
    tmp_plan = ROOT / "results" / "demo" / "_screen.txt"
    tmp_plan.parent.mkdir(parents=True, exist_ok=True)
    for i, (s, g) in enumerate(pairs):
        summ = run_planner(
            bin_seq, map_path, s, g,
            planner="sequential", threads=1, batch=0,
            max_time=screen_budget, seed=seed, plan_out=tmp_plan,
            tolerate_failure=True,
        )
        succ = int(summ.get("SUCCESS", 0))
        ttfs = float(summ.get("TIME_TO_FIRST_SOLUTION_S", -1.0))
        if succ:
            tag = "OK  "
            score = ttfs
            display = f"ttfs={ttfs:>7.3f}s"
        else:
            tag = "HARD"  # didn't solve within screen_budget -> best demo
            score = float("inf")
            display = f"ttfs  > {screen_budget:>4.2f}s"
        print(f"    [screen] problem {i}: {tag}  {display}", file=sys.stderr)
        if score > best_score:
            best_idx = i
            best_score = score
            best_ttfs_display = ttfs if succ else screen_budget
    try:
        tmp_plan.unlink()
    except FileNotFoundError:
        pass
    return best_idx, best_ttfs_display


# -- gif rendering ---------------------------------------------------------

def _viz_cmd(plan_path: pathlib.Path, gif_path: pathlib.Path,
             title: str, fps: int) -> list:
    return [
        "python3", str(SCRIPTS / "viz_arm.py"), str(plan_path),
        "--out", str(gif_path),
        "--link-length", str(MAP3_LINK_LENGTH),
        "--fps", str(fps),
        "--trail",
        "--title", title,
    ]


def render_gifs_parallel(jobs: list) -> list:
    """jobs: list of (plan_path, gif_path, title, fps). Launches each
    viz_arm.py as a subprocess concurrently; returns list of return codes."""
    procs = [
        subprocess.Popen(_viz_cmd(*job),
                         stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL)
        for job in jobs
    ]
    return [p.wait() for p in procs]


# -- reporting -------------------------------------------------------------

def _fmt_cell(summary: dict, key: str, fmt: str, no_sol: str) -> str:
    if not int(summary.get("SUCCESS", 0)):
        return no_sol
    return format(summary.get(key, 0), fmt)


def print_headline(seq: dict, omp: dict, *, threads: int, batch: int,
                   seed: int, max_time: float) -> None:
    bar = "=" * 78
    s_ok = bool(int(seq.get("SUCCESS", 0)))
    p_ok = bool(int(omp.get("SUCCESS", 0)))

    print()
    print(bar)
    print(f"  DEMO RESULTS   (seed={seed},  map=240x240 sparse arm,  "
          f"dofs={MAP3_DOFS}, link={MAP3_LINK_LENGTH})")
    print(bar)
    print(f"  {'planner':22s}  {'wall_time':>11s}  {'TTFS':>10s}  "
          f"{'cost':>10s}  {'verts':>8s}")
    print("  " + "-" * 74)

    def row(label: str, summ: dict) -> str:
        ok = bool(int(summ.get("SUCCESS", 0)))
        t  = summ.get("TIME_S", 0)
        ttfs = _fmt_cell(summ, "TIME_TO_FIRST_SOLUTION_S", "9.3f",
                         no_sol="  NO SOL ")
        cost = _fmt_cell(summ, "PATH_COST", "10.3f",
                         no_sol="    NO SOL")
        verts = int(summ.get("VERTICES_GENERATED", 0))
        tag = "" if ok else "  (timed out)"
        return (f"  {label:22s}  {t:>10.3f}s  {ttfs}s  "
                f"{cost}  {verts:>8d}{tag}")

    print(row("sequential", seq))
    print(row(f"parallel  (t={threads}, b={batch})", omp))
    print("  " + "-" * 74)

    s_ttfs = float(seq.get("TIME_TO_FIRST_SOLUTION_S", 0) or 0)
    p_ttfs = float(omp.get("TIME_TO_FIRST_SOLUTION_S", 0) or 0)
    s_v = float(seq.get("VERTICES_GENERATED", 0) or 0)
    p_v = float(omp.get("VERTICES_GENERATED", 0) or 0)
    s_t = float(seq.get("TIME_S", 0) or 0)
    p_t = float(omp.get("TIME_S", 0) or 0)

    thru_s = s_v / s_t if s_t > 0 else 0.0
    thru_p = p_v / p_t if p_t > 0 else 0.0
    thru_sp = (thru_p / thru_s) if thru_s > 0 else float("inf")
    print(f"  throughput (samples/s)  :  seq {thru_s:>7,.0f}   "
          f"parallel {thru_p:>7,.0f}   -> {thru_sp:>5.2f}x")

    if s_ok and p_ok:
        ttfs_sp = (s_ttfs / p_ttfs) if p_ttfs > 0 else float("inf")
        s_cost = float(seq.get("PATH_COST", 0))
        p_cost = float(omp.get("PATH_COST", 0))
        cost_ratio = (p_cost / s_cost) if s_cost > 0 else float("inf")
        if abs(cost_ratio - 1.0) < 0.02:
            cost_tag = "tie"
        elif cost_ratio < 1.0:
            cost_tag = "parallel finds a BETTER path"
        else:
            cost_tag = "sequential finds a better path"
        print(f"  TTFS speedup            :  seq {s_ttfs:.3f}s   "
              f"parallel {p_ttfs:.3f}s   -> {ttfs_sp:>5.2f}x")
        print(f"  cost ratio (parallel/seq):  {cost_ratio:>5.3f}"
              f"   ({cost_tag})")
    elif p_ok and not s_ok:
        # Best demo story: seq gave up, parallel delivered.
        lower_sp = max_time / p_ttfs if p_ttfs > 0 else float("inf")
        print(f"  SEQUENTIAL TIMED OUT ({max_time:.1f}s)   |   "
              f"PARALLEL FOUND A PATH in {p_ttfs:.3f}s")
        print(f"  ==> speedup lower-bound: {lower_sp:>5.1f}x  "
              f"(parallel delivered what sequential could not)")
    elif s_ok and not p_ok:
        print(f"  parallel timed out ({max_time:.1f}s)  --  "
              f"unusual; try another --seed")
    else:
        print(f"  both planners timed out; bump --max-time above "
              f"{max_time:.1f}s or pick another --seed")

    print(bar)
    print()


# -- main ------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0,
                    help="Master seed (0 = random). Same seed = same demo.")
    ap.add_argument("--max-time", type=float, default=2.0,
                    help="Per-planner wall-time budget in seconds "
                         "(default 2.0).")
    ap.add_argument("--threads",  type=int, default=8)
    ap.add_argument("--batch",    type=int, default=64)
    ap.add_argument("--candidates", type=int, default=6,
                    help="How many (start,goal) candidates to screen.")
    ap.add_argument("--out-dir", type=pathlib.Path,
                    default=ROOT / "results" / "demo",
                    help="Where to write map + plans + GIFs.")
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--no-render", action="store_true",
                    help="Skip the GIFs; just print the numbers.")
    args = ap.parse_args()

    bin_seq = ROOT / "bin" / "rrt_star"
    bin_omp = ROOT / "bin" / "rrt_star_omp"
    for b in (bin_seq, bin_omp):
        if not b.exists():
            print(f"[demo] missing binary {b}.  Run 'make' first.",
                  file=sys.stderr)
            return 1

    seed = args.seed or (int(time.time()) % 100000 + 1)
    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()

    # --- 1) generate a fresh sparse map ----------------------------------
    map_path = out_dir / "map.txt"
    print(f"[demo] seed={seed}   out_dir={out_dir}")
    print(f"[demo] generating fresh sparse arm map ...")
    grid = gen_map3(seed, map_path)
    save_map3_preview(grid, out_dir / "map.preview.png")

    # --- 2) candidates + screening ---------------------------------------
    print(f"[demo] generating {args.candidates} candidate start/goal pairs ...")
    pairs = generate_candidates(bin_seq, map_path, args.candidates, seed + 1)
    if not pairs:
        print("[demo] FAILED to generate any candidate pairs.", file=sys.stderr)
        return 2
    # Use the *same* RNG seed for the screen and for the final seq run so
    # the screened TTFS is exactly what we'll measure. Otherwise two
    # different RNG streams can disagree on which problem is "hard".
    plan_seed = seed + 100
    print(f"[demo] screening candidates for a challenging problem ...")
    idx, screen_ttfs = pick_interesting_problem(bin_seq, map_path, pairs,
                                                seed=plan_seed)
    start, goal = pairs[idx]
    print(f"[demo] chose candidate {idx}  (screen TTFS {screen_ttfs:.3f}s)")
    print(f"[demo]   start = {start}")
    print(f"[demo]   goal  = {goal}")

    # --- 3) full seq + parallel runs -------------------------------------
    seq_plan = out_dir / "seq.txt"
    omp_plan = out_dir / "parallel_t8_b64.txt"

    print(f"[demo] planning SEQUENTIAL  (budget {args.max_time:.1f}s) ...")
    seq_summary = run_planner(
        bin_seq, map_path, start, goal,
        planner="sequential", threads=1, batch=0,
        max_time=args.max_time, seed=plan_seed, plan_out=seq_plan,
        tolerate_failure=True,
    )
    print(f"[demo] planning PARALLEL t={args.threads} b={args.batch}  "
          f"(budget {args.max_time:.1f}s) ...")
    omp_summary = run_planner(
        bin_omp, map_path, start, goal,
        planner="batch_omp", threads=args.threads, batch=args.batch,
        max_time=args.max_time, seed=plan_seed, plan_out=omp_plan,
        tolerate_failure=True,
    )

    if not int(seq_summary.get("SUCCESS", 0)):
        print("[demo] WARNING: sequential did not solve within budget; "
              "rerun with a larger --max-time or a different --seed.",
              file=sys.stderr)
    if not int(omp_summary.get("SUCCESS", 0)):
        print("[demo] WARNING: parallel did not solve within budget; "
              "rerun with a larger --max-time or a different --seed.",
              file=sys.stderr)

    # --- 4) headline table ------------------------------------------------
    print_headline(seq_summary, omp_summary,
                   threads=args.threads, batch=args.batch,
                   seed=seed, max_time=args.max_time)

    # --- 5) GIFs (rendered concurrently for any planner that succeeded) --
    if not args.no_render:
        seq_gif = out_dir / "sequential.gif"
        omp_gif = out_dir / f"parallel_t{args.threads}_b{args.batch}.gif"
        jobs = []
        if int(seq_summary.get("SUCCESS", 0)):
            seq_title = (f"sequential   "
                         f"cost={seq_summary.get('PATH_COST', 0):.2f}   "
                         f"ttfs={seq_summary.get('TIME_TO_FIRST_SOLUTION_S', 0):.3f}s")
            jobs.append((seq_plan, seq_gif, seq_title, args.fps))
        if int(omp_summary.get("SUCCESS", 0)):
            omp_title = (f"parallel t={args.threads} b={args.batch}   "
                         f"cost={omp_summary.get('PATH_COST', 0):.2f}   "
                         f"ttfs={omp_summary.get('TIME_TO_FIRST_SOLUTION_S', 0):.3f}s")
            jobs.append((omp_plan, omp_gif, omp_title, args.fps))

        if not jobs:
            print("[demo] no plans to render (both planners timed out).",
                  file=sys.stderr)
        else:
            print(f"[demo] rendering {len(jobs)} GIF(s) to {out_dir}/ "
                  "in parallel (slowest step) ...")
            rcs = render_gifs_parallel(jobs)
            for (_, gif, _, _), rc in zip(jobs, rcs):
                if rc != 0:
                    print(f"[demo] GIF render FAILED: {gif} (rc={rc})",
                          file=sys.stderr)
                else:
                    print(f"    wrote {gif}")

    print(f"[demo] done in {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())

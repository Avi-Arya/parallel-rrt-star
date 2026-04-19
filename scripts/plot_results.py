#!/usr/bin/env python3
"""Plot benchmark results as per-problem speedup ratios.

The raw planning time swings by orders of magnitude between different
(start, goal) pairs -- the fast ones finish in ~1e-4 s, the hard ones
in ~1 s -- so averaging wall times across problems produces meaningless
statistics. Instead, for each problem we compute the ratio of sequential
time to parallel time (i.e. the speedup on that problem) and report
median + IQR of those per-problem ratios.

Usage:
    python scripts/plot_results.py \\
        --csv results/bench_map3/runs.csv \\
        --json-dir results/bench_map3/json \\
        --out-dir results/plots/map3 \\
        --env-label "arm map3 (200x200)"

    # cross-env summary (bar chart + table)
    python scripts/plot_results.py summary \\
        --env "arm map3:results/bench_map3/runs.csv" \\
        --env "maze3d:results/bench_maze3d/runs.csv" \\
        --out-dir results/plots/summary
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# --- small, consistent palette shared across every figure ----------------
CFG_COLORS = {
    "seq":      "#444444",
    "t1":       "#1f77b4",
    "t2":       "#2ca02c",
    "t4":       "#ff7f0e",
    "t8":       "#d62728",
    "t8_norew": "#8c564b",
}


def cfg_color(cfg: str) -> str:
    return CFG_COLORS.get(cfg, "#7f7f7f")


def cfg_sort_key(cfg: str):
    if cfg == "seq":
        return (0, 0, cfg)
    if cfg.startswith("t"):
        try:
            return (1, int(cfg[1:].split("_")[0]), cfg)
        except ValueError:
            pass
    return (2, 0, cfg)


def ensure_dir(p: pathlib.Path) -> pathlib.Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def savefig(fig, out_dir: pathlib.Path, name: str) -> None:
    path = out_dir / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight")
    print(f"  wrote {path}", file=sys.stderr)
    plt.close(fig)


# -------------------------------------------------------------------------
# CSV loading: attach a stable "cfg" tag and a "problem" id per row.
# -------------------------------------------------------------------------

def load_runs(csv_path: pathlib.Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    def cfg_label(r) -> str:
        if r["planner"] == "sequential":
            return "seq"
        base = f't{int(r["threads"])}'
        if "intra_batch_rewire" in r.index:
            try:
                if int(r["intra_batch_rewire"]) == 0:
                    return base + "_norew"
            except (ValueError, TypeError):
                pass
        return base

    df["cfg"] = df.apply(cfg_label, axis=1)

    # A "problem" is identified by its (start, goal) pair. benchmark.py
    # seeds each (problem, replicate) as
    #   seed = seed_base + replicate * 1000 + problem_idx
    # so `problem_idx = seed % 1000` recovers the problem regardless of
    # seed_base (as long as num_problems < 1000, which we always satisfy).
    df["problem"] = df["seed"].astype(int) % 1000
    return df


# -------------------------------------------------------------------------
# per-problem speedup helpers
# -------------------------------------------------------------------------

def per_problem_metric(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Return a DataFrame indexed by (problem, cfg) with the median of
    `col` across replicates (median is robust to outliers)."""
    df = df[df["success"] == 1]
    g = (df.groupby(["problem", "cfg"])[col]
           .median().reset_index())
    return g


def per_problem_ratio(per_prob: pd.DataFrame, col: str,
                       baseline_cfg: str = "seq") -> pd.DataFrame:
    """For each (problem, cfg), compute baseline/cfg ratio (so higher =
    better). Returns long-form DataFrame with columns
    [problem, cfg, ratio, baseline, value]."""
    base = (per_prob[per_prob["cfg"] == baseline_cfg]
            .set_index("problem")[col])
    rows = []
    for _, r in per_prob.iterrows():
        prob = r["problem"]
        if prob not in base.index:
            continue
        b = base.loc[prob]
        if not np.isfinite(b) or b <= 0 or not np.isfinite(r[col]) or r[col] <= 0:
            continue
        rows.append({
            "problem": prob,
            "cfg": r["cfg"],
            "baseline": b,
            "value": r[col],
            "ratio": b / r[col],
        })
    return pd.DataFrame(rows)


# -------------------------------------------------------------------------
# Plots
# -------------------------------------------------------------------------

def _box(ax, data_by_cfg: "dict[str, np.ndarray]",
         configs: list[str], *, ylabel: str, title: str,
         hline: float | None = 1.0) -> None:
    """Draw a vertical box plot, one box per config in `configs`."""
    values = [data_by_cfg.get(c, np.array([])) for c in configs]
    positions = np.arange(len(configs))
    bp = ax.boxplot(values, positions=positions, widths=0.55,
                    showmeans=True, meanline=True, patch_artist=True,
                    medianprops=dict(color="black", lw=1.5),
                    meanprops=dict(color="white", ls="--", lw=1.5))
    for patch, cfg in zip(bp["boxes"], configs):
        patch.set_facecolor(cfg_color(cfg))
        patch.set_alpha(0.85)
        patch.set_edgecolor("black")
    # annotate medians
    for pos, cfg in zip(positions, configs):
        vals = data_by_cfg.get(cfg, np.array([]))
        if len(vals):
            ax.text(pos, np.median(vals),
                    f" {np.median(vals):.2f}", va="center",
                    fontsize=8, color="black")
    ax.set_xticks(positions)
    ax.set_xticklabels(configs)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(True, axis="y", alpha=0.3)
    if hline is not None:
        ax.axhline(hline, color="gray", ls="--", lw=1, alpha=0.7)


def plot_env(df: pd.DataFrame, json_dir: pathlib.Path | None,
             out_dir: pathlib.Path, env_label: str) -> None:
    df_ok = df[df["success"] == 1]
    if df_ok.empty:
        print("  no successful runs", file=sys.stderr)
        return
    configs = sorted(df_ok["cfg"].unique(), key=cfg_sort_key)
    non_seq_cfgs = [c for c in configs if c != "seq"]

    # ---- ttfs speedup ---------------------------------------------------
    r_ttfs = per_problem_ratio(
        per_problem_metric(df_ok, "time_to_first_solution_s"),
        "time_to_first_solution_s", "seq")
    ttfs_by = {c: r_ttfs[r_ttfs["cfg"] == c]["ratio"].to_numpy()
               for c in non_seq_cfgs}

    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    _box(ax, ttfs_by, non_seq_cfgs,
         ylabel="speedup (seq TTFS / cfg TTFS)",
         title=f"Per-problem TTFS speedup — {env_label}")
    savefig(fig, out_dir, "speedup_ttfs")

    # ---- throughput speedup --------------------------------------------
    df_ok = df_ok.copy()
    df_ok["vps"] = df_ok["vertices"] / df_ok["total_time_s"]
    pp_vps = per_problem_metric(df_ok, "vps")
    r_vps = per_problem_ratio(pp_vps, "vps", "seq")
    # For throughput we want cfg/seq (higher = faster), so flip:
    r_vps["ratio"] = 1.0 / r_vps["ratio"]
    vps_by = {c: r_vps[r_vps["cfg"] == c]["ratio"].to_numpy()
              for c in non_seq_cfgs}
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    _box(ax, vps_by, non_seq_cfgs,
         ylabel="throughput speedup (cfg vps / seq vps)",
         title=f"Per-problem throughput speedup — {env_label}")
    savefig(fig, out_dir, "speedup_throughput")

    # ---- nearest-phase wall-share speedup ------------------------------
    # `t_nearest` is thread-summed CPU time; wall-share = t_nearest / threads.
    df_near = df_ok.copy()
    df_near["t_near_wall"] = (df_near["t_nearest"]
                              / df_near["threads"].clip(lower=1))
    pp_near = per_problem_metric(df_near, "t_near_wall")
    r_near = per_problem_ratio(pp_near, "t_near_wall", "seq")
    near_by = {c: r_near[r_near["cfg"] == c]["ratio"].to_numpy()
               for c in non_seq_cfgs}
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    _box(ax, near_by, non_seq_cfgs,
         ylabel="nearest-phase wall speedup",
         title=f"Per-problem nearest-neighbor speedup — {env_label}")
    savefig(fig, out_dir, "speedup_nearest")

    # ---- final cost ratio (normalized to seq) --------------------------
    pp_cost = per_problem_metric(df_ok, "path_cost")
    r_cost = per_problem_ratio(pp_cost, "path_cost", "seq")
    # Here we want cfg_cost / seq_cost (1.0 = same quality, <1 = better).
    r_cost["ratio"] = 1.0 / r_cost["ratio"]
    cost_by = {c: r_cost[r_cost["cfg"] == c]["ratio"].to_numpy()
               for c in non_seq_cfgs}
    fig, ax = plt.subplots(figsize=(6.5, 4.0))
    _box(ax, cost_by, non_seq_cfgs,
         ylabel="final cost ratio (cfg / seq)    [<1 is better]",
         title=f"Per-problem final path cost — {env_label}",
         hline=1.0)
    savefig(fig, out_dir, "cost_ratio")

    # ---- anytime cost convergence (normalized per problem) -------------
    if json_dir is not None and json_dir.is_dir():
        _plot_anytime(df_ok, json_dir, out_dir, env_label)

    # ---- summary bar: median speedup per config (TTFS, throughput, near)
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    x = np.arange(len(non_seq_cfgs))
    w = 0.28
    med_ttfs = [np.median(ttfs_by[c]) if len(ttfs_by[c]) else 0
                for c in non_seq_cfgs]
    med_vps  = [np.median(vps_by[c]) if len(vps_by[c]) else 0
                for c in non_seq_cfgs]
    med_near = [np.median(near_by[c]) if len(near_by[c]) else 0
                for c in non_seq_cfgs]
    ax.bar(x - w, med_ttfs, w, label="TTFS speedup",
           color="#1f77b4", edgecolor="black", linewidth=0.5)
    ax.bar(x,     med_vps,  w, label="throughput speedup",
           color="#ff7f0e", edgecolor="black", linewidth=0.5)
    ax.bar(x + w, med_near, w, label="nearest-phase speedup",
           color="#2ca02c", edgecolor="black", linewidth=0.5)
    for xi, (a, b, c) in enumerate(zip(med_ttfs, med_vps, med_near)):
        for dx, v in zip((-w, 0, w), (a, b, c)):
            ax.text(xi + dx, v, f" {v:.1f}", ha="center", va="bottom",
                    fontsize=8)
    ax.axhline(1.0, color="gray", ls="--", lw=1, alpha=0.7)
    ax.set_xticks(x); ax.set_xticklabels(non_seq_cfgs)
    ax.set_ylabel("median per-problem speedup  (seq = 1.0)")
    ax.set_title(f"Headline speedups — {env_label}")
    ax.grid(True, axis="y", alpha=0.3)
    ax.legend(fontsize=9, loc="upper left")
    savefig(fig, out_dir, "speedup_summary")


def _plot_anytime(df_ok: pd.DataFrame, json_dir: pathlib.Path,
                  out_dir: pathlib.Path, env_label: str) -> None:
    """Median + IQR cost convergence curve per config.
    Each trace is normalized by the problem's best-seen cost (across all
    configs) so problems with wildly different absolute costs become
    comparable."""
    # Gather traces by (problem, cfg, replicate).
    traces_by_cfg: "dict[str, list[tuple[int, list]]]" = {}
    best_by_problem: "dict[int, float]" = {}
    max_time = 0.0
    for jf in sorted(json_dir.glob("*.json")):
        try:
            with jf.open() as f:
                data = json.load(f)
        except Exception:
            continue
        if not data.get("success"):
            continue
        planner = data.get("planner", "")
        threads = int(data.get("threads", 1))
        if planner == "sequential":
            cfg = "seq"
        else:
            cfg = f"t{threads}"
            if int(data.get("config", {}).get("intra_batch_rewire", 1)) == 0:
                cfg += "_norew"
        problem = int(data.get("seed", 0)) % 1000
        ct = data.get("cost_trace", [])
        if not ct:
            continue
        # final (best) cost
        best_by_problem[problem] = min(best_by_problem.get(problem, np.inf),
                                        ct[-1][1])
        max_time = max(max_time, float(data.get("total_time_s", ct[-1][0])))
        traces_by_cfg.setdefault(cfg, []).append((problem, ct))
    if not traces_by_cfg:
        return

    t_grid = np.linspace(0.0, max_time, 150)

    def eval_trace(tr, t):
        if not tr or t < tr[0][0]:
            return np.inf
        c = tr[0][1]
        for (tt, cc) in tr:
            if tt <= t:
                c = cc
            else:
                break
        return c

    configs = sorted(traces_by_cfg.keys(), key=cfg_sort_key)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for cfg in configs:
        entries = traces_by_cfg[cfg]
        M = np.full((len(entries), len(t_grid)), np.nan)
        for i, (prob, tr) in enumerate(entries):
            norm = best_by_problem.get(prob, 1.0) or 1.0
            for j, t in enumerate(t_grid):
                v = eval_trace(tr, t)
                if np.isfinite(v):
                    M[i, j] = v / norm
        med = np.nanmedian(M, axis=0)
        lo  = np.nanpercentile(M, 25, axis=0)
        hi  = np.nanpercentile(M, 75, axis=0)
        color = cfg_color(cfg)
        ax.plot(t_grid, med, color=color, lw=2.2,
                label=f"{cfg}  (n={len(entries)})")
        ax.fill_between(t_grid, lo, hi, color=color, alpha=0.17, linewidth=0)
    ax.axhline(1.0, color="gray", ls="--", lw=1, alpha=0.6)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("cost / best-known cost  (this problem)")
    ax.set_title(f"Anytime convergence (normalized) — {env_label}")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9, framealpha=0.9, title="planner",
              loc="upper right")
    # Zoom in to [1.0, 1.5] if most data is there, but keep worst-case visible.
    ax.set_ylim(bottom=max(0.95, float(np.nanmin(ax.get_ylim()))))
    savefig(fig, out_dir, "anytime_cost")


# -------------------------------------------------------------------------
# Cross-env summary
# -------------------------------------------------------------------------

def plot_summary(env_specs: list[dict], out_dir: pathlib.Path) -> None:
    """Headline bar chart + markdown table across environments."""
    rows = []
    per_env_medians: dict[str, dict[str, float]] = {}  # env -> cfg -> med speedup
    thread_configs = ["t1", "t2", "t4", "t8"]

    for spec in env_specs:
        label = spec["label"]
        csv_path = pathlib.Path(spec["csv"])
        if not csv_path.exists():
            continue
        df = load_runs(csv_path)
        df_ok = df[df["success"] == 1].copy()
        if df_ok.empty:
            continue

        # ttfs and throughput per-problem ratios vs seq.
        pp_ttfs = per_problem_metric(df_ok, "time_to_first_solution_s")
        r_ttfs = per_problem_ratio(pp_ttfs, "time_to_first_solution_s", "seq")
        df_ok["vps"] = df_ok["vertices"] / df_ok["total_time_s"]
        pp_vps = per_problem_metric(df_ok, "vps")
        r_vps = per_problem_ratio(pp_vps, "vps", "seq")
        r_vps["ratio"] = 1.0 / r_vps["ratio"]

        df_near = df_ok.copy()
        df_near["t_near_wall"] = (df_near["t_nearest"]
                                   / df_near["threads"].clip(lower=1))
        pp_near = per_problem_metric(df_near, "t_near_wall")
        r_near = per_problem_ratio(pp_near, "t_near_wall", "seq")

        per_env_medians[label] = {}
        row = {"env": label, "problems": int(df_ok["problem"].nunique())}
        for cfg in thread_configs:
            vals = r_vps[r_vps["cfg"] == cfg]["ratio"].to_numpy()
            per_env_medians[label][cfg] = (float(np.median(vals))
                                            if len(vals) else np.nan)
        med_t8_ttfs = r_ttfs[r_ttfs["cfg"] == "t8"]["ratio"].to_numpy()
        med_t8_vps  = r_vps [r_vps ["cfg"] == "t8"]["ratio"].to_numpy()
        med_t8_near = r_near[r_near["cfg"] == "t8"]["ratio"].to_numpy()
        row["median TTFS speedup (t8)"] = (round(float(np.median(med_t8_ttfs)), 2)
                                             if len(med_t8_ttfs) else None)
        row["median throughput speedup (t8)"] = (round(float(np.median(med_t8_vps)), 2)
                                                   if len(med_t8_vps) else None)
        row["median nearest-phase speedup (t8)"] = (round(float(np.median(med_t8_near)), 2)
                                                      if len(med_t8_near) else None)
        # NN share at t=1 (fraction of wall that was in nearest)
        t1 = df_ok[df_ok["cfg"] == "t1"]
        if not t1.empty:
            share = float((t1["t_nearest"] / t1["total_time_s"]).mean())
            row["nearest CPU share @ t=1"] = f"{100.0*share:.0f}%"
        rows.append(row)

    # ---- speedup vs threads, one curve per env --------------------------
    if per_env_medians:
        fig, ax = plt.subplots(figsize=(7.5, 4.4))
        palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
                   "#9467bd", "#8c564b"]
        for i, (label, cfg_map) in enumerate(per_env_medians.items()):
            threads = sorted(int(c[1:]) for c in cfg_map
                             if c in ("t1", "t2", "t4", "t8")
                             and np.isfinite(cfg_map[c]))
            if not threads:
                continue
            ys = [cfg_map[f"t{t}"] for t in threads]
            ax.plot(threads, ys, "o-", lw=2, markersize=7,
                    color=palette[i % len(palette)], label=label)
        ideal = np.arange(1, 9)
        ax.plot(ideal, ideal, "--", color="gray", alpha=0.6,
                label="ideal (linear)")
        ax.set_xticks([1, 2, 4, 8])
        ax.set_xlim(0.8, 8.5)
        ax.set_xlabel("threads")
        ax.set_ylabel("median per-problem throughput speedup (seq = 1)")
        ax.set_title("Parallel speedup across environments")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=9)
        fig.tight_layout()
        savefig(fig, out_dir, "summary_speedup")

    if rows:
        tdf = pd.DataFrame(rows)
        csv_path = out_dir / "summary_table.csv"
        tdf.to_csv(csv_path, index=False)
        print(f"  wrote {csv_path}", file=sys.stderr)
        md = out_dir / "summary_table.md"
        cols = list(tdf.columns)
        widths = [max(len(str(c)),
                      *(len("" if pd.isna(v) else str(v))
                        for v in tdf[c].tolist())) for c in cols]

        def fmt(vals):
            return "| " + " | ".join(
                str("" if pd.isna(v) else v).ljust(w)
                for v, w in zip(vals, widths)) + " |"

        with md.open("w") as f:
            f.write(fmt(cols) + "\n")
            f.write("|" + "|".join("-" * (w + 2) for w in widths) + "|\n")
            for _, r in tdf.iterrows():
                f.write(fmt([r[c] for c in cols]) + "\n")
        print(f"  wrote {md}", file=sys.stderr)


# -------------------------------------------------------------------------
# CLI
# -------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="which")

    p_env = sub.add_parser("env", help="per-environment plots (default)")
    p_env.add_argument("--csv", required=True)
    p_env.add_argument("--json-dir", default=None)
    p_env.add_argument("--out-dir", required=True)
    p_env.add_argument("--env-label", default="env")

    p_sum = sub.add_parser("summary", help="cross-environment summary")
    p_sum.add_argument("--env", action="append", required=True,
                       help='repeat per env, format "LABEL:CSV"')
    p_sum.add_argument("--out-dir", required=True)

    args = ap.parse_args()

    if args.which == "summary":
        out_dir = ensure_dir(pathlib.Path(args.out_dir))
        specs = []
        for s in args.env:
            label, csv = s.split(":", 1)
            specs.append({"label": label, "csv": csv})
        plot_summary(specs, out_dir)
        return 0

    # "env" mode is the default if only --csv is given.
    if args.which is None:
        ap.error("pass 'env' or 'summary' as the subcommand")
    out_dir = ensure_dir(pathlib.Path(args.out_dir))
    df = load_runs(pathlib.Path(args.csv))
    print(f"[plot] loaded {len(df)} rows from {args.csv}", file=sys.stderr)
    jd = pathlib.Path(args.json_dir) if args.json_dir else None
    plot_env(df, jd, out_dir, args.env_label)
    return 0


if __name__ == "__main__":
    sys.exit(main())

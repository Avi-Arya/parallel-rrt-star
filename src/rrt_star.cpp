#include "rrt_star.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>

namespace rrtstar {
namespace {

// --- Karaman & Frazzoli near-radius helpers ------------------------------

double unitBallVolume(int d) {
    return std::pow(M_PI, d / 2.0) / std::tgamma(d / 2.0 + 1.0);
}

double gammaRRTStar(const Environment& env) {
    const int    d      = env.dim();
    const double mu     = env.domainMeasure();
    const double zeta   = unitBallVolume(d);
    const double safety = 1.1;  // stay >1 above the theoretical minimum
    return safety * std::pow(2.0 * (1.0 + 1.0 / d), 1.0 / d) *
           std::pow(mu / zeta, 1.0 / d);
}

double nearRadius(double gamma, int n, int d, double eps_cap) {
    if (n < 2) {
        return eps_cap > 0 ? eps_cap : std::numeric_limits<double>::infinity();
    }
    double r = gamma * std::pow(std::log(static_cast<double>(n)) /
                                static_cast<double>(n),
                                1.0 / d);
    if (eps_cap > 0 && r > eps_cap) r = eps_cap;
    return r;
}

// --- Path reconstruction -------------------------------------------------

std::vector<std::vector<double>> reconstructSparse(
    const std::vector<RRTStarNode>& tree, int goal_idx) {
    std::vector<std::vector<double>> wp;
    for (int i = goal_idx; i != -1; i = tree[i].parent) {
        wp.push_back(tree[i].q);
    }
    std::reverse(wp.begin(), wp.end());
    return wp;
}

// Densify via env.isValidEdge interpolation (matches HW2's output format).
// Timing is handled by the caller via a ScopedTimer around the call.
std::vector<std::vector<double>> densify(
    const Environment& env,
    const std::vector<std::vector<double>>& wp) {
    std::vector<std::vector<double>> out;
    if (wp.empty()) return out;
    std::vector<std::vector<double>> seg;
    for (size_t i = 0; i + 1 < wp.size(); ++i) {
        bool ok = env.isValidEdge(wp[i], wp[i + 1], &seg);
        if (!ok) {
            std::cerr << "[rrt_star] internal error: tree edge invalid on densify\n";
            return {};
        }
        for (size_t j = 0; j + 1 < seg.size(); ++j) out.push_back(seg[j]);
    }
    out.push_back(wp.back());
    return out;
}

}  // namespace

RRTStarResult planRRTStar(const Environment& env,
                          const std::vector<double>& start,
                          const std::vector<double>& goal,
                          const RRTStarConfig& cfg) {
    RRTStarResult R;
    Metrics& m = R.metrics;

    // --- Identity / config echo for the metrics dump. -------------------
    m.dim     = env.dim();
    m.seed    = cfg.seed;
    m.planner = "sequential";
    m.threads = 1;
    m.config["eps"]             = cfg.eps;
    m.config["goal_bias"]       = cfg.goal_bias;
    m.config["goal_tol"]        = cfg.goal_tol;
    m.config["max_near_radius"] = cfg.max_near_radius;
    m.config["max_iters"]       = static_cast<double>(cfg.max_iters);
    m.config["max_time_s"]      = cfg.max_time_s;
    m.config["target_cost"]     = cfg.target_cost;

    if (static_cast<int>(start.size()) != env.dim() ||
        static_cast<int>(goal.size())  != env.dim()) {
        std::cerr << "[rrt_star] start/goal dimension mismatch\n";
        return R;
    }

    // --- CC wrappers at the planner level; env stays uninstrumented. ---
    auto ccConfig = [&](const std::vector<double>& q) -> bool {
        ScopedTimer t(&m.cc_times.config_s);
        ++m.counters.cc_config_calls;
        return env.isValidConfig(q);
    };
    auto ccEdge = [&](const std::vector<double>& a,
                      const std::vector<double>& b) -> bool {
        ScopedTimer t(&m.cc_times.edge_s);
        ++m.counters.cc_edge_calls;
        return env.isValidEdge(a, b, nullptr);
    };

    if (!ccConfig(start) || !ccConfig(goal)) {
        std::cerr << "[rrt_star] start or goal is in collision\n";
        return R;
    }

    std::mt19937 rng(cfg.seed == 0 ? std::random_device{}() : cfg.seed);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    auto& tree = R.tree;
    tree.reserve(static_cast<size_t>(std::max<int64_t>(1024, cfg.max_iters / 4)));
    tree.push_back({start, -1, 0.0});

    const double gamma = gammaRRTStar(env);
    int    best_goal_idx  = -1;
    double best_goal_cost = std::numeric_limits<double>::infinity();

    // Capture first-improvement time and record the cost trace.
    auto record_improvement = [&](double now_s, double new_cost) {
        if (m.time_to_first_solution_s < 0) {
            m.time_to_first_solution_s = now_s;
            m.first_solution_cost      = new_cost;
        }
        m.cost_trace.emplace_back(now_s, new_cost);
    };

    const auto t0 = clock_type::now();
    int64_t iter = 0;
    for (; iter < cfg.max_iters; ++iter) {
        if (cfg.max_time_s > 0 &&
            elapsedSeconds(t0, clock_type::now()) >= cfg.max_time_s) {
            break;
        }
        if (cfg.target_cost > 0 && best_goal_cost <= cfg.target_cost) {
            break;
        }

        // --- 1) Sample (with goal bias) ---------------------------------
        std::vector<double> q_rand;
        {
            ScopedTimer t(&m.phase_times.sample);
            ++m.counters.samples_drawn;
            q_rand = (u01(rng) < cfg.goal_bias) ? goal : env.sample(rng);
        }

        // --- 2) Nearest neighbor + steer --------------------------------
        int near_idx = 0;
        {
            ScopedTimer t(&m.phase_times.nearest);
            ++m.counters.nn_queries;
            double best_d = env.distance(tree[0].q, q_rand);
            for (size_t i = 1; i < tree.size(); ++i) {
                double d = env.distance(tree[i].q, q_rand);
                if (d < best_d) { best_d = d; near_idx = static_cast<int>(i); }
            }
        }
        std::vector<double> q_new = env.steer(tree[near_idx].q, q_rand, cfg.eps);

        // --- 3) Local validity of q_new + edge from near ---------------
        if (!ccConfig(q_new)) continue;
        if (!ccEdge(tree[near_idx].q, q_new)) continue;
        ++m.counters.samples_valid;

        // --- 4) Near set -------------------------------------------------
        std::vector<int> near_idxs;
        const double r = nearRadius(gamma, static_cast<int>(tree.size()),
                                    env.dim(), cfg.max_near_radius);
        {
            ScopedTimer t(&m.phase_times.near);
            ++m.counters.near_queries;
            for (size_t i = 0; i < tree.size(); ++i) {
                if (env.distance(tree[i].q, q_new) <= r) {
                    near_idxs.push_back(static_cast<int>(i));
                }
            }
            m.counters.near_set_total_size +=
                static_cast<int64_t>(near_idxs.size());
        }

        // --- 5) Choose best parent --------------------------------------
        int    best_parent = near_idx;
        double best_cost   = tree[near_idx].cost + env.distance(tree[near_idx].q, q_new);
        {
            ScopedTimer t(&m.phase_times.choose_parent);
            for (int idx : near_idxs) {
                double c = tree[idx].cost + env.distance(tree[idx].q, q_new);
                if (c < best_cost && ccEdge(tree[idx].q, q_new)) {
                    best_cost   = c;
                    best_parent = idx;
                }
            }
        }

        // Insert q_new (fast; counted as "other").
        RRTStarNode new_node{std::move(q_new), best_parent, best_cost};
        int new_idx = static_cast<int>(tree.size());
        tree.push_back(std::move(new_node));
        ++m.counters.edges_added;

        // --- 6) Rewire the near set through q_new -----------------------
        {
            ScopedTimer t(&m.phase_times.rewire);
            const std::vector<double>& q_new_ref = tree[new_idx].q;
            for (int idx : near_idxs) {
                if (idx == best_parent) continue;
                double d = env.distance(q_new_ref, tree[idx].q);
                double c = tree[new_idx].cost + d;
                if (c < tree[idx].cost && ccEdge(q_new_ref, tree[idx].q)) {
                    tree[idx].parent = new_idx;
                    tree[idx].cost   = c;  // descendant costs left stale (see header)
                    ++m.counters.rewires_applied;
                }
            }
        }

        // --- 7) Goal check ---------------------------------------------
        {
            ScopedTimer t(&m.phase_times.goal_check);
            double d_goal = env.distance(tree[new_idx].q, goal);
            if (d_goal <= cfg.goal_tol) {
                double c = tree[new_idx].cost;
                if (c < best_goal_cost) {
                    best_goal_cost = c;
                    best_goal_idx  = new_idx;
                    record_improvement(elapsedSeconds(t0, clock_type::now()), c);
                }
            } else if (d_goal <= cfg.eps) {
                ++m.counters.goal_connects_tried;
                if (ccEdge(tree[new_idx].q, goal)) {
                    ++m.counters.goal_connects_ok;
                    double c = tree[new_idx].cost + d_goal;
                    if (c < best_goal_cost) {
                        RRTStarNode gnode{goal, new_idx, c};
                        int gidx = static_cast<int>(tree.size());
                        tree.push_back(std::move(gnode));
                        best_goal_cost = c;
                        best_goal_idx  = gidx;
                        record_improvement(elapsedSeconds(t0, clock_type::now()), c);
                    }
                }
            }
        }

        if (cfg.log_every > 0 && (iter + 1) % cfg.log_every == 0) {
            std::cerr << "[rrt_star] iter=" << (iter + 1)
                      << " tree=" << tree.size()
                      << " best_cost="
                      << (std::isfinite(best_goal_cost) ? best_goal_cost : -1.0)
                      << "\n";
        }
    }

    m.counters.iterations = iter;
    m.vertices = static_cast<int64_t>(tree.size());

    // --- 8) Densify + finalize -----------------------------------------
    if (best_goal_idx >= 0) {
        ScopedTimer t(&m.phase_times.densify);
        m.success   = true;
        m.path_cost = best_goal_cost;
        R.goal_node_idx = best_goal_idx;
        auto sparse = reconstructSparse(tree, best_goal_idx);
        R.dense_plan = densify(env, sparse);
        m.plan_length = static_cast<int64_t>(R.dense_plan.size());
    }

    const auto t_end = clock_type::now();
    m.total_time_s = elapsedSeconds(t0, t_end);

    // Derive "other" as the bookkeeping time not covered by named phases.
    double named = m.phase_times.sample + m.phase_times.nearest +
                   m.phase_times.near   + m.phase_times.choose_parent +
                   m.phase_times.rewire + m.phase_times.goal_check +
                   m.phase_times.densify;
    double other = m.total_time_s - named;
    if (other < 0) other = 0;  // clock skew guard
    m.phase_times.other = other;

    return R;
}

}  // namespace rrtstar

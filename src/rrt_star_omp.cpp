#include "rrt_star_omp.h"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <random>
#include <vector>

#include <omp.h>

#include "metrics.h"

namespace rrtstar {
namespace {

// --- Karaman & Frazzoli near-radius (same as sequential planner) --------

double unitBallVolume(int d) {
    return std::pow(M_PI, d / 2.0) / std::tgamma(d / 2.0 + 1.0);
}

double gammaRRTStar(const Environment& env) {
    const int    d      = env.dim();
    const double mu     = env.domainMeasure();
    const double zeta   = unitBallVolume(d);
    const double safety = 1.1;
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

// --- Per-thread scratch --------------------------------------------------

struct PerThread {
    std::mt19937 rng;
    PhaseTimes   phase;
    CCTimes      cc;
    Counters     counters;
};

// --- Per-candidate scratch (one per batch slot) --------------------------

struct BatchItem {
    bool accepted = false;            // passed all validity checks

    std::vector<double> q_new;
    int                 best_parent = -1;  // index into the *pre-batch* tree
    double              best_cost   = 0.0;
    std::vector<int>    near_idxs;         // indices into pre-batch tree

    // Goal connection info computed in parallel; applied serially.
    bool   goal_reached_exact = false;     // dist(q_new, goal) <= goal_tol
    bool   goal_connectable   = false;     // dist <= eps and ccEdge OK
    double goal_direct_cost   = 0.0;       // best_cost + dist(q_new, goal)

    // Index of this batch item in the merged tree (set during merge;
    // -1 if not accepted).
    int    merged_idx = -1;
};

// --- Path reconstruction + densify (same as sequential) -----------------

std::vector<std::vector<double>> reconstructSparse(
    const std::vector<RRTStarNode>& tree, int goal_idx) {
    std::vector<std::vector<double>> wp;
    for (int i = goal_idx; i != -1; i = tree[i].parent) {
        wp.push_back(tree[i].q);
    }
    std::reverse(wp.begin(), wp.end());
    return wp;
}

std::vector<std::vector<double>> densify(
    const Environment& env,
    const std::vector<std::vector<double>>& wp) {
    std::vector<std::vector<double>> out;
    if (wp.empty()) return out;
    std::vector<std::vector<double>> seg;
    for (size_t i = 0; i + 1 < wp.size(); ++i) {
        bool ok = env.isValidEdge(wp[i], wp[i + 1], &seg);
        if (!ok) {
            std::cerr << "[rrt_star_omp] internal error: tree edge invalid on densify\n";
            return {};
        }
        for (size_t j = 0; j + 1 < seg.size(); ++j) out.push_back(seg[j]);
    }
    out.push_back(wp.back());
    return out;
}

// Aggregates per-thread phase times / CC times / counters into the final
// Metrics struct.
void mergePerThread(const std::vector<PerThread>& threads, Metrics* m) {
    for (const auto& t : threads) {
        m->phase_times.sample        += t.phase.sample;
        m->phase_times.nearest       += t.phase.nearest;
        m->phase_times.near          += t.phase.near;
        m->phase_times.choose_parent += t.phase.choose_parent;
        m->phase_times.goal_check    += t.phase.goal_check;
        m->cc_times.config_s         += t.cc.config_s;
        m->cc_times.edge_s           += t.cc.edge_s;
        m->counters.samples_drawn   += t.counters.samples_drawn;
        m->counters.samples_valid   += t.counters.samples_valid;
        m->counters.nn_queries      += t.counters.nn_queries;
        m->counters.near_queries    += t.counters.near_queries;
        m->counters.near_set_total_size += t.counters.near_set_total_size;
        m->counters.cc_config_calls += t.counters.cc_config_calls;
        m->counters.cc_edge_calls   += t.counters.cc_edge_calls;
        m->counters.goal_connects_tried += t.counters.goal_connects_tried;
        m->counters.goal_connects_ok    += t.counters.goal_connects_ok;
    }
}

}  // namespace

RRTStarResult planBatchRRTStar(const Environment& env,
                               const std::vector<double>& start,
                               const std::vector<double>& goal,
                               const BatchRRTStarConfig& cfg) {
    RRTStarResult R;
    Metrics& m = R.metrics;

    // --- Identity / config echo --------------------------------------
    m.dim     = env.dim();
    m.seed    = cfg.seed;
    m.planner = "batch_omp";
    m.config["eps"]             = cfg.eps;
    m.config["goal_bias"]       = cfg.goal_bias;
    m.config["goal_tol"]        = cfg.goal_tol;
    m.config["max_near_radius"] = cfg.max_near_radius;
    m.config["max_iters"]       = static_cast<double>(cfg.max_iters);
    m.config["max_time_s"]      = cfg.max_time_s;
    m.config["target_cost"]     = cfg.target_cost;
    m.config["batch_size"]      = static_cast<double>(cfg.batch_size);
    m.config["intra_batch_rewire"] = cfg.intra_batch_rewire ? 1.0 : 0.0;

    if (static_cast<int>(start.size()) != env.dim() ||
        static_cast<int>(goal.size())  != env.dim()) {
        std::cerr << "[rrt_star_omp] start/goal dimension mismatch\n";
        return R;
    }

    // --- OpenMP setup ------------------------------------------------
    const int requested_threads =
        cfg.num_threads > 0 ? cfg.num_threads : omp_get_max_threads();
    omp_set_num_threads(requested_threads);
    m.threads = requested_threads;

    // One RNG + scratch struct per thread; deterministic per (seed, tid).
    std::vector<PerThread> threads(requested_threads);
    {
        const uint64_t base = cfg.seed == 0 ? std::random_device{}() : cfg.seed;
        for (int t = 0; t < requested_threads; ++t) {
            std::seed_seq ss{
                static_cast<std::uint32_t>(base & 0xffffffffu),
                static_cast<std::uint32_t>(base >> 32),
                static_cast<std::uint32_t>(t)
            };
            threads[t].rng.seed(ss);
        }
    }

    // --- Trivial start/goal validity check (on main thread) ---------
    {
        ScopedTimer ct(&m.cc_times.config_s);
        ++m.counters.cc_config_calls;
        if (!env.isValidConfig(start)) {
            std::cerr << "[rrt_star_omp] start is in collision\n";
            return R;
        }
    }
    {
        ScopedTimer ct(&m.cc_times.config_s);
        ++m.counters.cc_config_calls;
        if (!env.isValidConfig(goal)) {
            std::cerr << "[rrt_star_omp] goal is in collision\n";
            return R;
        }
    }

    auto& tree = R.tree;
    tree.reserve(static_cast<size_t>(std::max<int64_t>(1024, cfg.max_iters / 4)));
    tree.push_back({start, -1, 0.0});

    const double gamma = gammaRRTStar(env);
    const int    K     = std::max(1, cfg.batch_size);

    int    best_goal_idx  = -1;
    double best_goal_cost = std::numeric_limits<double>::infinity();

    auto record_improvement = [&](double now_s, double new_cost) {
        if (m.time_to_first_solution_s < 0) {
            m.time_to_first_solution_s = now_s;
            m.first_solution_cost      = new_cost;
        }
        m.cost_trace.emplace_back(now_s, new_cost);
    };

    // We count per-candidate iterations so --max-iters semantics match
    // the sequential planner.
    int64_t total_candidates_done = 0;

    const auto t0 = clock_type::now();
    int64_t batch_no = 0;

    for (;; ++batch_no) {
        // Budget checks (wall-time / iter / cost).
        double now_s = elapsedSeconds(t0, clock_type::now());
        if (cfg.max_time_s > 0 && now_s >= cfg.max_time_s) break;
        if (cfg.max_iters > 0 && total_candidates_done >= cfg.max_iters) break;
        if (cfg.target_cost > 0 && best_goal_cost <= cfg.target_cost) break;

        const int snap_size = static_cast<int>(tree.size());
        std::vector<BatchItem> batch(K);

        // ---- 1) Parallel batch body ------------------------------------
        #pragma omp parallel
        {
            const int tid = omp_get_thread_num();
            PerThread& pt = threads[tid];
            std::uniform_real_distribution<double> u01(0.0, 1.0);

            #pragma omp for schedule(dynamic, 1) nowait
            for (int i = 0; i < K; ++i) {
                BatchItem& item = batch[i];

                // 1a. Sample.
                std::vector<double> q_rand;
                {
                    ScopedTimer t(&pt.phase.sample);
                    ++pt.counters.samples_drawn;
                    q_rand = (u01(pt.rng) < cfg.goal_bias) ? goal : env.sample(pt.rng);
                }

                // 1b. Nearest neighbor in snapshot.
                int    near_idx = 0;
                double near_d   = env.distance(tree[0].q, q_rand);
                {
                    ScopedTimer t(&pt.phase.nearest);
                    ++pt.counters.nn_queries;
                    for (int j = 1; j < snap_size; ++j) {
                        double d = env.distance(tree[j].q, q_rand);
                        if (d < near_d) { near_d = d; near_idx = j; }
                    }
                }

                // 1c. Steer.
                std::vector<double> q_new =
                    env.steer(tree[near_idx].q, q_rand, cfg.eps);

                // 1d. Config validity of q_new.
                {
                    ScopedTimer t(&pt.cc.config_s);
                    ++pt.counters.cc_config_calls;
                    if (!env.isValidConfig(q_new)) continue;
                }

                // 1e. Edge near -> q_new.
                {
                    ScopedTimer t(&pt.cc.edge_s);
                    ++pt.counters.cc_edge_calls;
                    if (!env.isValidEdge(tree[near_idx].q, q_new, nullptr)) continue;
                }
                ++pt.counters.samples_valid;

                // 1f. Near set (against snapshot).
                const double r = nearRadius(gamma, snap_size, env.dim(), cfg.max_near_radius);
                std::vector<int> near_idxs;
                {
                    ScopedTimer t(&pt.phase.near);
                    ++pt.counters.near_queries;
                    for (int j = 0; j < snap_size; ++j) {
                        if (env.distance(tree[j].q, q_new) <= r) {
                            near_idxs.push_back(j);
                        }
                    }
                    pt.counters.near_set_total_size +=
                        static_cast<int64_t>(near_idxs.size());
                }

                // 1g. Choose best parent (CCing only strictly-better candidates).
                int    best_parent = near_idx;
                double best_cost   =
                    tree[near_idx].cost + env.distance(tree[near_idx].q, q_new);
                {
                    ScopedTimer t(&pt.phase.choose_parent);
                    for (int idx : near_idxs) {
                        double c = tree[idx].cost + env.distance(tree[idx].q, q_new);
                        if (c >= best_cost) continue;
                        bool ok;
                        {
                            ScopedTimer tc(&pt.cc.edge_s);
                            ++pt.counters.cc_edge_calls;
                            ok = env.isValidEdge(tree[idx].q, q_new, nullptr);
                        }
                        if (ok) {
                            best_cost   = c;
                            best_parent = idx;
                        }
                    }
                }

                // 1h. Goal connection check (expensive CC done here in parallel).
                {
                    ScopedTimer t(&pt.phase.goal_check);
                    double d_goal = env.distance(q_new, goal);
                    if (d_goal <= cfg.goal_tol) {
                        item.goal_reached_exact = true;
                        item.goal_direct_cost   = best_cost;
                    } else if (d_goal <= cfg.eps) {
                        ++pt.counters.goal_connects_tried;
                        bool ok;
                        {
                            ScopedTimer tc(&pt.cc.edge_s);
                            ++pt.counters.cc_edge_calls;
                            ok = env.isValidEdge(q_new, goal, nullptr);
                        }
                        if (ok) {
                            ++pt.counters.goal_connects_ok;
                            item.goal_connectable = true;
                            item.goal_direct_cost = best_cost + d_goal;
                        }
                    }
                }

                // 1i. Commit to the batch slot.
                item.accepted    = true;
                item.q_new       = std::move(q_new);
                item.best_parent = best_parent;
                item.best_cost   = best_cost;
                item.near_idxs   = std::move(near_idxs);
            }
        } // end parallel region

        // ---- 2) Serial merge -------------------------------------------
        for (int i = 0; i < K; ++i) {
            BatchItem& item = batch[i];
            if (!item.accepted) continue;
            int new_idx = static_cast<int>(tree.size());
            tree.push_back({item.q_new, item.best_parent, item.best_cost});
            item.merged_idx = new_idx;
            ++m.counters.edges_added;
        }

        // ---- 3) Intra-batch rewire (serial, cheap: O(K^2 + K * near)) --
        //
        // For each newly added node b in this batch, try two things:
        //   (a) another batch-mate may be a better parent for b;
        //   (b) b may be a better parent for any other batch-mate or for
        //       any snapshot-node in its near-set.
        // This recovers the AO conditions that blind-batch insertion lost.
        if (cfg.intra_batch_rewire) {
            ScopedTimer t(&m.phase_times.rewire);

            auto try_ccEdge = [&](const std::vector<double>& a,
                                  const std::vector<double>& b) {
                ScopedTimer tc(&m.cc_times.edge_s);
                ++m.counters.cc_edge_calls;
                return env.isValidEdge(a, b, nullptr);
            };

            for (int i = 0; i < K; ++i) {
                BatchItem& item_i = batch[i];
                if (item_i.merged_idx < 0) continue;
                const int idx_i = item_i.merged_idx;
                const double r_i = nearRadius(gamma, static_cast<int>(tree.size()),
                                              env.dim(), cfg.max_near_radius);

                // (a) Better parent among other batch-mates.
                for (int j = 0; j < K; ++j) {
                    if (j == i) continue;
                    const BatchItem& item_j = batch[j];
                    if (item_j.merged_idx < 0) continue;
                    const int idx_j = item_j.merged_idx;
                    double d = env.distance(tree[idx_j].q, tree[idx_i].q);
                    if (d > r_i) continue;
                    double c = tree[idx_j].cost + d;
                    if (c < tree[idx_i].cost &&
                        try_ccEdge(tree[idx_j].q, tree[idx_i].q)) {
                        tree[idx_i].parent = idx_j;
                        tree[idx_i].cost   = c;
                    }
                }

                // (b) b may improve any node in its pre-batch near set, or
                //     any batch-mate within radius.
                // Against pre-batch near set:
                for (int nb : item_i.near_idxs) {
                    double d = env.distance(tree[idx_i].q, tree[nb].q);
                    if (d > r_i) continue;
                    double c = tree[idx_i].cost + d;
                    if (c < tree[nb].cost &&
                        try_ccEdge(tree[idx_i].q, tree[nb].q)) {
                        tree[nb].parent = idx_i;
                        tree[nb].cost   = c;
                        ++m.counters.rewires_applied;
                    }
                }
                // Against other batch-mates:
                for (int j = 0; j < K; ++j) {
                    if (j == i) continue;
                    const BatchItem& item_j = batch[j];
                    if (item_j.merged_idx < 0) continue;
                    const int idx_j = item_j.merged_idx;
                    double d = env.distance(tree[idx_i].q, tree[idx_j].q);
                    if (d > r_i) continue;
                    double c = tree[idx_i].cost + d;
                    if (c < tree[idx_j].cost &&
                        try_ccEdge(tree[idx_i].q, tree[idx_j].q)) {
                        tree[idx_j].parent = idx_i;
                        tree[idx_j].cost   = c;
                        ++m.counters.rewires_applied;
                    }
                }
            }
        }

        // ---- 4) Goal bookkeeping (serial) ------------------------------
        for (int i = 0; i < K; ++i) {
            const BatchItem& item = batch[i];
            if (item.merged_idx < 0) continue;
            int new_idx = item.merged_idx;
            double now_s = elapsedSeconds(t0, clock_type::now());

            if (item.goal_reached_exact) {
                double c = tree[new_idx].cost;
                if (c < best_goal_cost) {
                    best_goal_cost = c;
                    best_goal_idx  = new_idx;
                    record_improvement(now_s, c);
                }
            } else if (item.goal_connectable) {
                double c = tree[new_idx].cost + env.distance(tree[new_idx].q, goal);
                if (c < best_goal_cost) {
                    RRTStarNode gnode{goal, new_idx, c};
                    int gidx = static_cast<int>(tree.size());
                    tree.push_back(std::move(gnode));
                    best_goal_cost = c;
                    best_goal_idx  = gidx;
                    record_improvement(now_s, c);
                }
            }
        }

        total_candidates_done += K;

        // Optional per-batch callback (used by convergence visualizer).
        if (cfg.after_batch_cb) {
            cfg.after_batch_cb(elapsedSeconds(t0, clock_type::now()),
                               tree, best_goal_cost, best_goal_idx);
        }

        if (cfg.log_every > 0 && ((batch_no + 1) * K) / cfg.log_every !=
                                 (batch_no * K) / cfg.log_every) {
            std::cerr << "[rrt_star_omp] batch=" << (batch_no + 1)
                      << " candidates=" << total_candidates_done
                      << " tree=" << tree.size()
                      << " best_cost="
                      << (std::isfinite(best_goal_cost) ? best_goal_cost : -1.0)
                      << "\n";
        }
    }

    // ---- Finalize metrics ------------------------------------------
    mergePerThread(threads, &m);
    m.counters.iterations = total_candidates_done;
    m.vertices            = static_cast<int64_t>(tree.size());

    if (best_goal_idx >= 0) {
        ScopedTimer t(&m.phase_times.densify);
        m.success   = true;
        m.path_cost = best_goal_cost;
        R.goal_node_idx = best_goal_idx;
        auto sparse  = reconstructSparse(tree, best_goal_idx);
        R.dense_plan = densify(env, sparse);
        m.plan_length = static_cast<int64_t>(R.dense_plan.size());
    }

    const auto t_end = clock_type::now();
    m.total_time_s = elapsedSeconds(t0, t_end);

    // For the OMP planner, per-phase times are SUMS across threads, so the
    // usual "other = total - sum(phases)" invariant doesn't apply. We zero
    // `other` and document the semantics elsewhere. `total_time_s` remains
    // pure wall time.
    m.phase_times.other = 0.0;

    return R;
}

}  // namespace rrtstar

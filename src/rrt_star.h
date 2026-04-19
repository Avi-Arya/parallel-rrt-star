#pragma once

#include <cstdint>
#include <random>
#include <vector>

#include "environment.h"
#include "metrics.h"

namespace rrtstar {

struct RRTStarConfig {
    // Planner knobs.
    double   eps             = 0.5;      // max step size in env metric
    double   goal_bias       = 0.05;     // probability of sampling the goal
    double   goal_tol        = 1e-3;     // "reached goal" tolerance in metric
    // If >= 0, caps the near-radius. 0 or negative -> no cap.
    double   max_near_radius = 1.5;
    // Stopping criteria (whichever fires first).
    int64_t  max_iters       = 200000;
    double   max_time_s      = 5.0;
    // Optional: stop when a solution with cost <= this is found.
    double   target_cost     = -1.0;
    // RNG seed. 0 -> non-deterministic.
    uint64_t seed            = 0;
    // Print progress every N iterations (0 = quiet).
    int64_t  log_every       = 0;
};

struct RRTStarNode {
    std::vector<double> q;
    int parent = -1;
    double cost = 0.0;   // cost-to-come from the root (start)
};

struct RRTStarResult {
    Metrics metrics;
    // Dense, interpolated plan (ready to write to the HW2 output format).
    // Empty if no solution was found.
    std::vector<std::vector<double>> dense_plan;
    // The underlying RRT* tree nodes (handy for debugging / visualization).
    std::vector<RRTStarNode> tree;
    int goal_node_idx = -1;
};

// Sequential RRT* (Karaman & Frazzoli). Environment supplies metric,
// sampling, and collision checking; the planner is environment-agnostic.
RRTStarResult planRRTStar(const Environment& env,
                          const std::vector<double>& start,
                          const std::vector<double>& goal,
                          const RRTStarConfig& config);

}  // namespace rrtstar

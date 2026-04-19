#pragma once

#include <cstdint>
#include <vector>

#include "environment.h"
#include "metrics.h"
#include "rrt_star.h"  // reuses RRTStarNode / RRTStarResult

namespace rrtstar {

struct BatchRRTStarConfig {
    // Same algorithm knobs as the sequential planner.
    double   eps             = 0.5;
    double   goal_bias       = 0.05;
    double   goal_tol        = 1e-3;
    double   max_near_radius = 1.5;

    // Budget (whichever fires first).
    int64_t  max_iters       = 200000;   // counts individual candidates, not batches
    double   max_time_s      = 5.0;
    double   target_cost     = -1.0;

    // RNG seed. 0 -> non-deterministic.
    uint64_t seed            = 0;

    // --- Parallel-specific knobs ---
    // Candidates sampled per batch. Should be >= num_threads for good load.
    int      batch_size           = 32;
    // 0 -> use omp_get_max_threads().
    int      num_threads          = 0;
    // Run the serial intra-batch rewire pass that lets batch-mates parent /
    // rewire each other. Preserves the Karaman & Frazzoli AO conditions.
    bool     intra_batch_rewire   = true;

    int64_t  log_every            = 0;
};

// OpenMP-parallel "batch RRT*": per outer iteration, sample K candidates in
// parallel, do their NN / parent-find / CC concurrently against a tree
// snapshot, then merge into the tree serially.  Optionally runs an
// intra-batch rewire pass so batch-mates can be each other's parents / be
// rewired through each other (recovers the AO conditions).
RRTStarResult planBatchRRTStar(const Environment& env,
                               const std::vector<double>& start,
                               const std::vector<double>& goal,
                               const BatchRRTStarConfig& cfg);

}  // namespace rrtstar

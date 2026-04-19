#pragma once

#include <chrono>
#include <cstdint>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace rrtstar {

// --- Clock helpers --------------------------------------------------------

using clock_type = std::chrono::steady_clock;

inline double elapsedSeconds(clock_type::time_point start,
                             clock_type::time_point end) {
    return std::chrono::duration<double>(end - start).count();
}

// RAII scope-timer: on destruction, adds the elapsed wall time to a
// caller-owned double accumulator. Used for both phase timers and the
// nested CC subtotals.
struct ScopedTimer {
    clock_type::time_point t0;
    double* acc;
    explicit ScopedTimer(double* a)
        : t0(clock_type::now()), acc(a) {}
    ~ScopedTimer() {
        if (acc) *acc += std::chrono::duration<double>(
                              clock_type::now() - t0).count();
    }
    ScopedTimer(const ScopedTimer&) = delete;
    ScopedTimer& operator=(const ScopedTimer&) = delete;
};

// --- Metrics payload ------------------------------------------------------
//
// Two classes of timers, both reported, non-overlapping *within* each class:
//
//   * Phase timers partition wall time by iteration stage:
//     sample + nearest + near + choose_parent + rewire + goal_check +
//     densify + other  ≈  total_time_s.
//
//   * CC subtotals (cc_config_time_s, cc_edge_time_s) measure time spent
//     *inside* env collision-check calls. They overlap with the phases
//     that trigger CC (mainly choose_parent / rewire / goal_check /
//     nearest-on-sample-validity). Interpret as: "of all that phase time,
//     this much was CC."
//
struct PhaseTimes {
    double sample        = 0.0;
    double nearest       = 0.0;
    double near          = 0.0;
    double choose_parent = 0.0;
    double rewire        = 0.0;
    double goal_check    = 0.0;
    double densify       = 0.0;
    double other         = 0.0;  // derived: total - sum(named phases)
};

struct CCTimes {
    double config_s = 0.0;  // env.isValidConfig time
    double edge_s   = 0.0;  // env.isValidEdge time
};

struct Counters {
    int64_t iterations          = 0;
    int64_t samples_drawn       = 0;
    int64_t samples_valid       = 0;   // passed isValidConfig on q_new
    int64_t nn_queries          = 0;
    int64_t near_queries        = 0;
    int64_t near_set_total_size = 0;   // sum of |near set| over queries
    int64_t cc_config_calls     = 0;
    int64_t cc_edge_calls       = 0;
    int64_t edges_added         = 0;
    int64_t rewires_applied     = 0;
    int64_t goal_connects_tried = 0;
    int64_t goal_connects_ok    = 0;
};

struct Metrics {
    // Identity / config echo.
    std::string env_kind;
    std::string map_path;
    int         dim = 0;
    std::string planner = "sequential";
    int         threads = 1;       // meaningful for Phase 3+.
    uint64_t    seed = 0;
    // Echoed planner config for reproducibility.
    std::map<std::string, double> config;

    // Outcome.
    bool     success       = false;
    double   total_time_s  = 0.0;
    int64_t  vertices      = 0;
    int64_t  plan_length   = 0;
    double   path_cost     = 0.0;
    double   time_to_first_solution_s = -1.0;
    double   first_solution_cost      = -1.0;

    // Breakdowns.
    PhaseTimes phase_times;
    CCTimes    cc_times;
    Counters   counters;

    // Anytime convergence trace: (time_s, best_cost) on each improvement.
    std::vector<std::pair<double, double>> cost_trace;

    // Writes a pretty-printed JSON document. Returns true on success.
    bool writeJSON(const std::string& path) const;

    // Appends a one-line CSV summary. Writes a header if the file does not
    // exist. Returns true on success.
    bool appendCSV(const std::string& path) const;
};

}  // namespace rrtstar

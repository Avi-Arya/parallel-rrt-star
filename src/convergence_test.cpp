// Standalone convergence test for RRT* rewire correctness.
//
// Builds a trivial 2D point-robot environment with a known analytical
// optimal cost, runs the sequential and OpenMP planners for a fixed wall
// budget, and prints the cost trace so you can see whether the path cost
// actually converges toward the optimum.
//
// Build (from project/):
//   make convergence_test
// Run (default 30 s per planner):
//   bin/convergence_test
//   bin/convergence_test 60      # 60 s per planner
//
// The two hardcoded scenarios are:
//   1. Empty 100x100 box. Optimal = Euclidean distance (straight line).
//      Every suboptimality here comes from wiggly first-solution paths that
//      rewire must straighten out.
//   2. 100x100 box with a central axis-aligned obstacle. Optimal = the
//      two-corner path around the obstacle (closed-form below).

#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "environment.h"
#include "rrt_star.h"

#ifdef RRTSTAR_WITH_OMP
#include "rrt_star_omp.h"
#endif

namespace {

// --- Trivial 2D point-robot environment --------------------------------

class Box2DEnvironment : public rrtstar::Environment {
public:
    // Empty W x H box if obstacle width/height are 0.
    Box2DEnvironment(double W, double H,
                     double ox = 0.0, double oy = 0.0,
                     double ow = 0.0, double oh = 0.0)
        : W_(W), H_(H), ox_(ox), oy_(oy), ow_(ow), oh_(oh) {}

    int dim() const override { return 2; }

    bool isValidConfig(const std::vector<double>& q) const override {
        const double x = q[0], y = q[1];
        if (x < 0.0 || x > W_ || y < 0.0 || y > H_) return false;
        if (ow_ > 0.0 && oh_ > 0.0 &&
            x >= ox_ && x <= ox_ + ow_ &&
            y >= oy_ && y <= oy_ + oh_) return false;
        return true;
    }

    bool isValidEdge(const std::vector<double>& a,
                     const std::vector<double>& b,
                     std::vector<std::vector<double>>* out) const override {
        const double dx = b[0] - a[0], dy = b[1] - a[1];
        const double len = std::sqrt(dx * dx + dy * dy);
        constexpr double step = 0.1;  // fine CC, trivial env is cheap.
        const int n = std::max(2,
            static_cast<int>(std::ceil(len / step)) + 1);
        if (out) { out->clear(); out->reserve(n); }
        for (int i = 0; i < n; ++i) {
            const double t = static_cast<double>(i) / (n - 1);
            std::vector<double> q{a[0] + t * dx, a[1] + t * dy};
            if (!isValidConfig(q)) {
                if (out) out->clear();
                return false;
            }
            if (out) out->push_back(std::move(q));
        }
        return true;
    }

    double distance(const std::vector<double>& a,
                    const std::vector<double>& b) const override {
        const double dx = a[0] - b[0], dy = a[1] - b[1];
        return std::sqrt(dx * dx + dy * dy);
    }

    std::vector<double> steer(const std::vector<double>& from,
                              const std::vector<double>& to,
                              double eps) const override {
        const double dx = to[0] - from[0], dy = to[1] - from[1];
        const double len = std::sqrt(dx * dx + dy * dy);
        if (len <= eps) return to;
        const double s = eps / len;
        return {from[0] + s * dx, from[1] + s * dy};
    }

    std::vector<double> sample(std::mt19937& rng) const override {
        std::uniform_real_distribution<double> ux(0.0, W_), uy(0.0, H_);
        return {ux(rng), uy(rng)};
    }

    double domainMeasure() const override { return W_ * H_; }

private:
    double W_, H_, ox_, oy_, ow_, oh_;
};

// --- Pretty-printing helpers -------------------------------------------

void printHeader(const std::string& tag) {
    std::cout << "\n" << std::string(72, '-') << "\n"
              << "  " << tag << "\n"
              << std::string(72, '-') << "\n";
}

void printResult(const std::string& label,
                 const rrtstar::Metrics& m,
                 double optimal) {
    std::cout << "\n  " << label << "\n";
    if (!m.success) {
        std::cout << "    FAILED to find a solution within the time budget\n";
        return;
    }
    std::cout << std::fixed << std::setprecision(4);
    std::cout << "    vertices:        " << m.vertices << "\n";
    std::cout << "    first solution:  cost = " << m.first_solution_cost
              << "   at t = " << m.time_to_first_solution_s << " s"
              << "   (ratio to optimal = "
              << (m.first_solution_cost / optimal) << ")\n";
    std::cout << "    final solution:  cost = " << m.path_cost
              << "                     (ratio to optimal = "
              << (m.path_cost / optimal) << ")\n";
    std::cout << "    improvement:     "
              << (100.0 * (m.first_solution_cost - m.path_cost)
                        / m.first_solution_cost)
              << " %   across "
              << m.cost_trace.size() << " rewire improvements\n";

    // Print the whole cost trace at a modest max to avoid spamming.
    std::cout << "    cost_trace (t, cost, ratio):\n";
    const size_t N = m.cost_trace.size();
    const size_t max_rows = 20;
    const size_t stride   = std::max<size_t>(1, N / max_rows);
    for (size_t i = 0; i < N; i += stride) {
        const auto& [t, c] = m.cost_trace[i];
        std::cout << "      t = " << std::setw(7) << t << " s"
                  << "   cost = " << std::setw(8) << c
                  << "   ratio = " << std::setw(6) << (c / optimal) << "\n";
    }
    if ((N - 1) % stride != 0 && N > 0) {
        const auto& [t, c] = m.cost_trace.back();
        std::cout << "      t = " << std::setw(7) << t << " s"
                  << "   cost = " << std::setw(8) << c
                  << "   ratio = " << std::setw(6) << (c / optimal)
                  << "   <- final\n";
    }
}

// --- Run both planners on one scenario ---------------------------------

void runScenario(const std::string& name,
                 rrtstar::Environment& env,
                 const std::vector<double>& start,
                 const std::vector<double>& goal,
                 double optimal,
                 double max_time_s,
                 double eps,
                 double max_near_radius) {
    printHeader(name);
    std::cout << "  start = (" << start[0] << ", " << start[1] << ")"
              << "   goal  = (" << goal[0] << ", " << goal[1] << ")\n"
              << "  optimal cost (analytical) = " << optimal << "\n"
              << "  budget  = " << max_time_s << " s per planner\n"
              << "  eps     = " << eps
              << "   max_near_radius = " << max_near_radius << "\n";

    // --- sequential ---
    {
        rrtstar::RRTStarConfig cfg;
        cfg.eps             = eps;
        cfg.goal_bias       = 0.05;
        cfg.goal_tol        = 1e-3;
        cfg.max_near_radius = max_near_radius;
        cfg.max_time_s      = max_time_s;
        cfg.max_iters       = 1'000'000'000;  // effectively time-bounded
        cfg.seed            = 42;

        auto res = rrtstar::planRRTStar(env, start, goal, cfg);
        printResult("sequential (seed = 42)", res.metrics, optimal);
    }

#ifdef RRTSTAR_WITH_OMP
    // --- batch OMP (t = 8, b = 64) ---
    {
        rrtstar::BatchRRTStarConfig cfg;
        cfg.eps                = eps;
        cfg.goal_bias          = 0.05;
        cfg.goal_tol           = 1e-3;
        cfg.max_near_radius    = max_near_radius;
        cfg.max_time_s         = max_time_s;
        cfg.max_iters          = 1'000'000'000;
        cfg.seed               = 42;
        cfg.batch_size         = 64;
        cfg.num_threads        = 8;
        cfg.intra_batch_rewire = true;

        auto res = rrtstar::planBatchRRTStar(env, start, goal, cfg);
        printResult("batch_omp (t = 8, b = 64, intra_batch_rewire = ON, seed = 42)",
                    res.metrics, optimal);
    }

    // --- batch OMP with rewire OFF (ablation) ---
    {
        rrtstar::BatchRRTStarConfig cfg;
        cfg.eps                = eps;
        cfg.goal_bias          = 0.05;
        cfg.goal_tol           = 1e-3;
        cfg.max_near_radius    = max_near_radius;
        cfg.max_time_s         = max_time_s;
        cfg.max_iters          = 1'000'000'000;
        cfg.seed               = 42;
        cfg.batch_size         = 64;
        cfg.num_threads        = 8;
        cfg.intra_batch_rewire = false;

        auto res = rrtstar::planBatchRRTStar(env, start, goal, cfg);
        printResult("batch_omp (t = 8, b = 64, intra_batch_rewire = OFF, seed = 42)",
                    res.metrics, optimal);
    }
#else
    std::cout << "\n  (RRTSTAR_WITH_OMP not defined; skipping parallel runs.\n"
              << "   Build with `make convergence_test` to include them.)\n";
#endif
}

}  // namespace

int main(int argc, char** argv) {
    double max_time_s = 30.0;
    if (argc > 1) max_time_s = std::stod(argv[1]);

    std::cout << "Convergence test for RRT* rewire."
              << "  Budget per planner: " << max_time_s << " s.\n"
              << "We expect the final cost to approach optimal (ratio -> 1.0)\n"
              << "if the rewire passes are doing their job.\n";

    // --- Scenario 1: empty box, optimal = Euclidean straight line --------
    {
        Box2DEnvironment env(100.0, 100.0);
        const std::vector<double> start{1.0, 1.0};
        const std::vector<double> goal{99.0, 99.0};
        const double optimal = std::sqrt(2.0) * 98.0;  // 138.5929...
        runScenario("Scenario 1: empty 100x100 box (optimal = straight line)",
                    env, start, goal, optimal, max_time_s,
                    /*eps=*/5.0, /*max_near_radius=*/15.0);
    }

    // --- Scenario 2: central obstacle, optimal = two-corner detour -------
    //
    // Obstacle: axis-aligned square [40, 60] x [40, 60].
    // Start = (10, 50), Goal = (90, 50).
    // Direct line y = 50 goes straight through the obstacle.
    // Also any single-corner hop (e.g. start -> (40,40) -> goal) crosses
    // the obstacle, so the shortest collision-free path must touch TWO
    // corners (e.g. (40,40) and (60,40), or the symmetric top pair).
    // Cost = 2 * sqrt(30^2 + 10^2) + 20 = 2 * sqrt(1000) + 20 ~ 83.2456.
    {
        Box2DEnvironment env(100.0, 100.0, 40.0, 40.0, 20.0, 20.0);
        const std::vector<double> start{10.0, 50.0};
        const std::vector<double> goal{90.0, 50.0};
        const double optimal =
            2.0 * std::sqrt(30.0 * 30.0 + 10.0 * 10.0) + 20.0;
        runScenario(
            "Scenario 2: central 20x20 obstacle (optimal = 2-corner detour)",
            env, start, goal, optimal, max_time_s,
            /*eps=*/4.0, /*max_near_radius=*/12.0);
    }

    std::cout << "\n" << std::string(72, '=') << "\n"
              << "  DONE. Look at the `ratio = ...` column: if rewire works,\n"
              << "  the final ratio should be ~1.0x (empty box) or within a\n"
              << "  few percent of 1.0x (obstacle case, because RRT*'s near\n"
              << "  radius doesn't perfectly hug corners).\n"
              << std::string(72, '=') << "\n";

    return 0;
}

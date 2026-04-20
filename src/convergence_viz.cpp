// Convergence visualizer: runs RRT* on a hardcoded 2D point-robot
// environment at several time checkpoints and dumps tree + best-plan
// snapshots to disk, for the Python plotter to turn into a 4-panel
// figure showing rewire convergence over time.
//
// Build (from project/):
//   make convergence_viz
// Run:
//   bin/convergence_viz <out_dir> [t1 t2 t3 t4]
//   # default checkpoint times: 0.02 0.2 2.0 10.0 (seconds)
//
// Outputs in <out_dir>:
//   env.txt            -- domain + obstacles + start + goal
//   snap_<i>.txt       -- tree (x y parent) + best plan, one per checkpoint
//
// The environment mirrors (roughly) the standard RRT* "growth over time"
// figure you see in the slides: 20x20 domain centered at the origin,
// a few axis-aligned obstacles, start near center, goal in the top-right
// corner. Feel free to tweak the obstacle list if you want a different
// visual.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "environment.h"
#include "rrt_star.h"
#include "rrt_star_omp.h"

namespace {

// --- Axis-aligned rectangle obstacle in 2D ------------------------------
struct Rect {
    double x0, y0, x1, y1;  // x0 < x1, y0 < y1
    bool contains(double x, double y) const {
        return x >= x0 && x <= x1 && y >= y0 && y <= y1;
    }
};

// 2D point robot in [xmin, xmax] x [ymin, ymax] with a list of rectangular
// obstacles.
class Point2DEnvironment : public rrtstar::Environment {
public:
    Point2DEnvironment(double xmin, double xmax,
                       double ymin, double ymax,
                       std::vector<Rect> obstacles)
        : xmin_(xmin), xmax_(xmax), ymin_(ymin), ymax_(ymax),
          obstacles_(std::move(obstacles)) {}

    int dim() const override { return 2; }

    bool isValidConfig(const std::vector<double>& q) const override {
        const double x = q[0], y = q[1];
        if (x < xmin_ || x > xmax_ || y < ymin_ || y > ymax_) return false;
        for (const auto& r : obstacles_) {
            if (r.contains(x, y)) return false;
        }
        return true;
    }

    bool isValidEdge(const std::vector<double>& a,
                     const std::vector<double>& b,
                     std::vector<std::vector<double>>* out) const override {
        const double dx = b[0] - a[0], dy = b[1] - a[1];
        const double len = std::sqrt(dx * dx + dy * dy);
        constexpr double step = 0.05;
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
        std::uniform_real_distribution<double> ux(xmin_, xmax_);
        std::uniform_real_distribution<double> uy(ymin_, ymax_);
        return {ux(rng), uy(rng)};
    }

    double domainMeasure() const override {
        return (xmax_ - xmin_) * (ymax_ - ymin_);
    }

    double xmin() const { return xmin_; }
    double xmax() const { return xmax_; }
    double ymin() const { return ymin_; }
    double ymax() const { return ymax_; }
    const std::vector<Rect>& obstacles() const { return obstacles_; }

private:
    double xmin_, xmax_, ymin_, ymax_;
    std::vector<Rect> obstacles_;
};

// --- Snapshot I/O ------------------------------------------------------

void writeEnv(const Point2DEnvironment& env,
              const std::vector<double>& start,
              const std::vector<double>& goal,
              const std::string& path) {
    std::ofstream f(path);
    f << "# domain\n";
    f << env.xmin() << " " << env.xmax() << " "
      << env.ymin() << " " << env.ymax() << "\n";
    f << "# start\n";
    f << start[0] << " " << start[1] << "\n";
    f << "# goal\n";
    f << goal[0] << " " << goal[1] << "\n";
    f << "# n_obstacles\n";
    f << env.obstacles().size() << "\n";
    f << "# obstacles (x0 y0 x1 y1)\n";
    for (const auto& r : env.obstacles()) {
        f << r.x0 << " " << r.y0 << " " << r.x1 << " " << r.y1 << "\n";
    }
}

// Reconstruct the parent-chain path from the tree. No densification —
// the straight-line segments between nodes render fine at this scale.
std::vector<std::vector<double>> reconstructPath(
    const std::vector<rrtstar::RRTStarNode>& tree, int goal_idx) {
    std::vector<std::vector<double>> path;
    for (int i = goal_idx; i != -1; i = tree[i].parent) {
        path.push_back(tree[i].q);
    }
    std::reverse(path.begin(), path.end());
    return path;
}

void writeSnapshot(const std::vector<rrtstar::RRTStarNode>& tree,
                   double best_cost,
                   int best_idx,
                   double elapsed_s,
                   double checkpoint_s,
                   const std::string& path) {
    std::ofstream f(path);
    f << "# budget_s (checkpoint nominal time)\n" << checkpoint_s << "\n";
    const bool success = (best_idx >= 0);
    f << "# success cost ttfs\n"
      << (success ? 1 : 0) << " "
      << (success ? best_cost : 0.0) << " "
      << elapsed_s << "\n";
    f << "# n_nodes\n" << tree.size() << "\n";
    f << "# nodes (x y parent cost)\n";
    for (const auto& n : tree) {
        f << n.q[0] << " " << n.q[1] << " " << n.parent
          << " " << n.cost << "\n";
    }
    std::vector<std::vector<double>> plan =
        success ? reconstructPath(tree, best_idx)
                : std::vector<std::vector<double>>{};
    f << "# n_plan\n" << plan.size() << "\n";
    f << "# plan (x y)\n";
    for (const auto& p : plan) {
        f << p[0] << " " << p[1] << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: " << argv[0]
                  << " <out_dir> [t1 t2 t3 t4]\n";
        return 1;
    }
    const std::string out_dir = argv[1];

    std::vector<double> checkpoints;
    if (argc >= 6) {
        for (int i = 2; i < 6; ++i) checkpoints.push_back(std::stod(argv[i]));
    } else {
        // Logarithmic spacing so early panels show a visibly sparse tree
        // with individual branches, while late panels show near-optimal
        // path quality. First checkpoint is tuned to land just after the
        // parallel planner finds its first (usually suboptimal) solution.
        checkpoints = {0.015, 0.08, 0.5, 5.0};
    }

    // --- Hardcoded environment (reference-figure style, but harder) ------
    // 30x30 domain from (-15, -15) to (15, 15). Start in the lower-left,
    // goal in the upper-right, with a dense obstacle field that forces
    // a long, visibly wiggly first-solution path so rewire has real work
    // to do between panels.
    std::vector<Rect> obstacles = {
        // Big central block complex ("L" shape).
        {  -3.0,  -2.0,   6.0,   1.0},   // horizontal arm
        {   3.0,  -2.0,   6.0,   7.0},   // vertical arm
        // Long thin upper barrier with a gap around x = -2.
        { -12.0,   8.0,  -4.0,   9.5},
        {  -1.0,   8.0,  12.0,   9.5},
        // Lower barriers with a winding gap.
        { -12.0,  -7.0,  -6.0,  -5.5},
        {  -2.0,  -7.0,   6.0,  -5.5},
        {   9.0,  -7.0,  13.0,  -5.5},
        // Left-side vertical bar.
        { -11.0,  -3.0,  -9.0,   4.0},
        // Upper-right stub that narrows the goal approach.
        {   8.0,   3.5,  12.0,   5.0},
        // Lower-left square + lower-right square to force lateral detours.
        { -13.0, -13.0,  -9.0,  -9.5},
        {   8.0, -13.0,  12.0,  -9.5},
    };
    Point2DEnvironment env(-15.0, 15.0, -15.0, 15.0, std::move(obstacles));
    const std::vector<double> start{-13.5, -11.5};  // lower-left corner
    const std::vector<double> goal { 13.0,  12.0};  // upper-right corner

    // Basic sanity check (fail loudly if user modified obstacles into
    // an invalid start/goal).
    if (!env.isValidConfig(start)) {
        std::cerr << "start is in collision; tweak obstacle list.\n";
        return 2;
    }
    if (!env.isValidConfig(goal)) {
        std::cerr << "goal is in collision; tweak obstacle list.\n";
        return 2;
    }

    // Write the env once.
    writeEnv(env, start, goal, out_dir + "/env.txt");

    // One fresh planner run per checkpoint, same seed. This is a tiny bit
    // wasteful (we redo work) but keeps the planner interface untouched
    // and makes the snapshots self-contained.
    const uint64_t seed = 42;
    const double eps = 0.8;
    // Keep the near-radius cap modest so the first solution is visibly
    // suboptimal (rewire only cleans up locally, not globally).
    const double near_cap = 2.5;

    // Single long run of the parallel planner (t=8, b=64, rewire ON).
    // Snapshots are captured mid-run via the callback so all panels are
    // samples of the SAME tree evolution -- guarantees a monotonic cost
    // curve across panels, independent of OMP scheduling noise that
    // would otherwise differ between separate relaunches.
    rrtstar::BatchRRTStarConfig cfg;
    cfg.eps             = eps;
    // Low goal bias on purpose: the first solution should be visibly
    // suboptimal so that rewire has real work to do between panels.
    cfg.goal_bias       = 0.01;
    cfg.goal_tol        = 1e-3;
    cfg.max_near_radius = near_cap;
    cfg.max_iters       = 1'000'000'000;
    cfg.max_time_s      = checkpoints.back();
    cfg.seed            = seed;
    cfg.batch_size      = 64;
    cfg.num_threads     = 8;
    cfg.intra_batch_rewire = true;

    size_t next_checkpoint = 0;
    cfg.after_batch_cb = [&](double elapsed_s,
                             const std::vector<rrtstar::RRTStarNode>& tree,
                             double best_cost,
                             int    best_idx) {
        // Fire any checkpoints we've just crossed this batch.
        while (next_checkpoint < checkpoints.size() &&
               elapsed_s >= checkpoints[next_checkpoint]) {
            std::ostringstream name;
            name << out_dir << "/snap_" << next_checkpoint << ".txt";
            writeSnapshot(tree, best_cost, best_idx, elapsed_s,
                          checkpoints[next_checkpoint], name.str());
            std::cerr << "[convergence_viz] checkpoint " << next_checkpoint
                      << " t=" << elapsed_s << "s"
                      << " tree=" << tree.size()
                      << " cost="
                      << (best_idx >= 0 ? best_cost : -1.0) << "\n";
            ++next_checkpoint;
        }
    };

    std::cerr << "[convergence_viz] single run, budget="
              << cfg.max_time_s << "s, checkpoints={";
    for (size_t i = 0; i < checkpoints.size(); ++i) {
        std::cerr << checkpoints[i] << (i + 1 < checkpoints.size() ? "," : "");
    }
    std::cerr << "}\n";

    auto res = rrtstar::planBatchRRTStar(env, start, goal, cfg);

    // If the planner stopped before later checkpoints fired (e.g. path
    // converged early and budget elapsed), snapshot the final state for
    // each unfired checkpoint so the figure still has N panels.
    while (next_checkpoint < checkpoints.size()) {
        std::ostringstream name;
        name << out_dir << "/snap_" << next_checkpoint << ".txt";
        writeSnapshot(res.tree, res.metrics.path_cost, res.goal_node_idx,
                      res.metrics.total_time_s,
                      checkpoints[next_checkpoint], name.str());
        std::cerr << "[convergence_viz] (final) checkpoint "
                  << next_checkpoint << "\n";
        ++next_checkpoint;
    }

    return 0;
}

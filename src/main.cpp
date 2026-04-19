#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <memory>
#include <regex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "arm_environment.h"
#include "environment.h"
#include "maze3d_environment.h"
#include "metrics.h"
#include "rrt_star.h"
#ifdef RRTSTAR_WITH_OMP
#include "rrt_star_omp.h"
#endif

namespace {

// ----- simple CLI parsing ------------------------------------------------
struct Args {
    std::string mode = "plan";      // "plan" or "generate-pairs"
    int         num_pairs = 5;      // used only in generate-pairs
    std::string env_kind = "arm";   // "arm" for now; "maze3d" in Phase 6.
    std::string map_path;
    int         num_dofs = 5;
    int         link_length = 10;   // grid cells; arm environment only
    std::string start_csv;
    std::string goal_csv;
    std::string planner = "sequential";  // "sequential" for now.
    std::string output_path = "plan.txt";
    std::string metrics_json_path;  // empty -> don't write
    std::string metrics_csv_path;   // empty -> don't append
    double      eps = 0.5;
    double      goal_bias = 0.05;
    double      max_near_radius = 1.5;
    int64_t     max_iters = 200000;
    double      max_time_s = 5.0;
    double      target_cost = -1.0;
    uint64_t    seed = 0;
    int64_t     log_every = 0;
    // Parallel-specific (only used for --planner batch_omp).
    int         batch_size = 32;
    int         threads    = 0;   // 0 -> omp_get_max_threads()
    bool        intra_batch_rewire = true;
};

void usage(const char* prog) {
    std::cerr <<
        "Usage: " << prog << " [options]\n"
        "  --mode {plan|generate-pairs}    mode (default: plan)\n"
        "  --num-pairs N                   number of pairs (generate-pairs only; default: 5)\n"
        "  --env {arm|maze3d}              environment kind (default: arm)\n"
        "  --map <path>                    path to map file\n"
        "  --dofs N                        number of arm DOFs (default: 5; arm only)\n"
        "  --link-length N                 arm link length in cells (default: 10; arm only)\n"
        "  --start \"a,b,c,...\"             start configuration\n"
        "  --goal  \"a,b,c,...\"             goal configuration\n"
        "  --planner {sequential|batch_omp}  planner variant (default: sequential)\n"
        "  --batch-size <int>              candidates per batch (batch_omp only; default: 32)\n"
        "  --threads <int>                 OpenMP threads (0 = max; default: 0)\n"
        "  --intra-batch-rewire {on|off}   run intra-batch rewire pass (default: on)\n"
        "  --output <path>                 output plan file (default: plan.txt)\n"
        "  --metrics-json <path>           also dump metrics as JSON\n"
        "  --metrics-csv  <path>           also append a one-line CSV summary\n"
        "  --eps <float>                   RRT* step size (default: 0.5)\n"
        "  --goal-bias <float>             goal sampling bias (default: 0.05)\n"
        "  --max-near-radius <float>       cap on near-ball radius (default: 1.5; <=0 disables)\n"
        "  --max-iters <int>               iteration budget (default: 200000)\n"
        "  --max-time <float>              wall-time budget in seconds (default: 5.0)\n"
        "  --target-cost <float>           stop once cost <= this (default: -1 off)\n"
        "  --seed <uint64>                 RNG seed; 0 = nondeterministic (default: 0)\n"
        "  --log-every <int>               print iter/cost every N iters (default: 0 = quiet)\n";
}

std::vector<double> parseCSV(const std::string& s) {
    std::vector<double> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (tok.empty()) continue;
        out.push_back(std::stod(tok));
    }
    return out;
}

bool argEq(const char* a, const char* b) { return std::strcmp(a, b) == 0; }

Args parseArgs(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const char* k = argv[i];
        auto need = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "missing value for " << name << "\n";
                usage(argv[0]);
                std::exit(2);
            }
            return argv[++i];
        };
        if      (argEq(k, "--mode"))            a.mode        = need("--mode");
        else if (argEq(k, "--num-pairs"))       a.num_pairs   = std::atoi(need("--num-pairs"));
        else if (argEq(k, "--env"))             a.env_kind    = need("--env");
        else if (argEq(k, "--map"))             a.map_path    = need("--map");
        else if (argEq(k, "--dofs"))            a.num_dofs    = std::atoi(need("--dofs"));
        else if (argEq(k, "--link-length"))     a.link_length = std::atoi(need("--link-length"));
        else if (argEq(k, "--start"))           a.start_csv   = need("--start");
        else if (argEq(k, "--goal"))            a.goal_csv    = need("--goal");
        else if (argEq(k, "--planner"))         a.planner     = need("--planner");
        else if (argEq(k, "--output"))          a.output_path = need("--output");
        else if (argEq(k, "--metrics-json"))    a.metrics_json_path = need("--metrics-json");
        else if (argEq(k, "--metrics-csv"))     a.metrics_csv_path  = need("--metrics-csv");
        else if (argEq(k, "--eps"))             a.eps         = std::atof(need("--eps"));
        else if (argEq(k, "--goal-bias"))       a.goal_bias   = std::atof(need("--goal-bias"));
        else if (argEq(k, "--max-near-radius")) a.max_near_radius = std::atof(need("--max-near-radius"));
        else if (argEq(k, "--max-iters"))       a.max_iters   = std::atoll(need("--max-iters"));
        else if (argEq(k, "--max-time"))        a.max_time_s  = std::atof(need("--max-time"));
        else if (argEq(k, "--target-cost"))     a.target_cost = std::atof(need("--target-cost"));
        else if (argEq(k, "--seed"))            a.seed        = std::strtoull(need("--seed"), nullptr, 10);
        else if (argEq(k, "--log-every"))       a.log_every   = std::atoll(need("--log-every"));
        else if (argEq(k, "--batch-size"))      a.batch_size  = std::atoi(need("--batch-size"));
        else if (argEq(k, "--threads"))         a.threads     = std::atoi(need("--threads"));
        else if (argEq(k, "--intra-batch-rewire")) {
            std::string v = need("--intra-batch-rewire");
            if (v == "on" || v == "1" || v == "true")   a.intra_batch_rewire = true;
            else if (v == "off" || v == "0" || v == "false") a.intra_batch_rewire = false;
            else { std::cerr << "--intra-batch-rewire expects on/off\n"; std::exit(2); }
        }
        else if (argEq(k, "-h") || argEq(k, "--help")) { usage(argv[0]); std::exit(0); }
        else {
            std::cerr << "unknown arg: " << k << "\n"; usage(argv[0]); std::exit(2);
        }
    }
    return a;
}

// Same output format as HW2: first line is the map filename, then each
// line is a comma-separated configuration (with a trailing comma). This is
// what visualizer.py and verifier.out expect.
void writeHW2Plan(const std::string& map_path,
                  const std::vector<std::vector<double>>& plan,
                  const std::string& out_path) {
    std::ofstream f(out_path, std::ios::trunc);
    if (!f.is_open()) {
        throw std::runtime_error("cannot open output file: " + out_path);
    }
    f << map_path << "\n";
    for (const auto& row : plan) {
        for (double v : row) f << v << ",";
        f << "\n";
    }
}

}  // namespace

int main(int argc, char** argv) try {
    Args a = parseArgs(argc, argv);

    // Both modes need an env; generate-pairs just needs --map and --dofs.
    if (a.map_path.empty()) {
        std::cerr << "--map is required\n";
        usage(argv[0]);
        return 2;
    }

    std::unique_ptr<rrtstar::Environment> env;
    if (a.env_kind == "arm") {
        env = std::make_unique<rrtstar::ArmEnvironment>(a.map_path, a.num_dofs,
                                                        a.link_length);
    } else if (a.env_kind == "maze3d") {
        env = std::make_unique<rrtstar::Maze3DEnvironment>(a.map_path);
    } else {
        std::cerr << "unsupported --env: " << a.env_kind
                  << " (expected 'arm' or 'maze3d')\n";
        return 2;
    }

    // ---- generate-pairs mode ----------------------------------------
    if (a.mode == "generate-pairs") {
        if (a.num_pairs <= 0) {
            std::cerr << "--num-pairs must be positive\n";
            return 2;
        }
        std::mt19937 rng(a.seed == 0 ? std::random_device{}() : a.seed);
        int generated = 0;
        int attempts = 0;
        const int kMaxAttempts = a.num_pairs * 10000;
        while (generated < a.num_pairs && attempts < kMaxAttempts) {
            ++attempts;
            auto s = env->sample(rng);
            auto g = env->sample(rng);
            if (!env->isValidConfig(s) || !env->isValidConfig(g)) continue;
            // Deterministic output: comma-joined start, pipe, comma-joined goal.
            for (size_t i = 0; i < s.size(); ++i) {
                std::cout << s[i] << (i + 1 == s.size() ? "" : ",");
            }
            std::cout << "|";
            for (size_t i = 0; i < g.size(); ++i) {
                std::cout << g[i] << (i + 1 == g.size() ? "" : ",");
            }
            std::cout << "\n";
            ++generated;
        }
        if (generated < a.num_pairs) {
            std::cerr << "generate-pairs: only produced " << generated
                      << "/" << a.num_pairs << " after " << attempts
                      << " attempts (map too obstructed?)\n";
            return 1;
        }
        return 0;
    }

    if (a.start_csv.empty() || a.goal_csv.empty()) {
        std::cerr << "--start and --goal are required in plan mode\n";
        usage(argv[0]);
        return 2;
    }

    std::vector<double> start = parseCSV(a.start_csv);
    std::vector<double> goal  = parseCSV(a.goal_csv);
    if (static_cast<int>(start.size()) != env->dim() ||
        static_cast<int>(goal.size())  != env->dim()) {
        std::cerr << "start/goal dimension (" << start.size() << "/" << goal.size()
                  << ") does not match env dim (" << env->dim() << ")\n";
        return 2;
    }

    rrtstar::RRTStarConfig cfg;
    cfg.eps             = a.eps;
    cfg.goal_bias       = a.goal_bias;
    cfg.max_near_radius = a.max_near_radius;
    cfg.max_iters       = a.max_iters;
    cfg.max_time_s      = a.max_time_s;
    cfg.target_cost     = a.target_cost;
    cfg.seed            = a.seed;
    cfg.log_every       = a.log_every;

    rrtstar::RRTStarResult R;
    if (a.planner == "sequential") {
        R = rrtstar::planRRTStar(*env, start, goal, cfg);
    } else if (a.planner == "batch_omp") {
#ifdef RRTSTAR_WITH_OMP
        rrtstar::BatchRRTStarConfig bcfg;
        bcfg.eps             = a.eps;
        bcfg.goal_bias       = a.goal_bias;
        bcfg.max_near_radius = a.max_near_radius;
        bcfg.max_iters       = a.max_iters;
        bcfg.max_time_s      = a.max_time_s;
        bcfg.target_cost     = a.target_cost;
        bcfg.seed            = a.seed;
        bcfg.log_every       = a.log_every;
        bcfg.batch_size      = a.batch_size;
        bcfg.num_threads     = a.threads;
        bcfg.intra_batch_rewire = a.intra_batch_rewire;
        R = rrtstar::planBatchRRTStar(*env, start, goal, bcfg);
#else
        std::cerr << "--planner batch_omp requires the OpenMP build "
                     "(use bin/rrt_star_omp, built by `make omp`)\n";
        return 2;
#endif
    } else {
        std::cerr << "unsupported --planner: " << a.planner
                  << " (expected 'sequential' or 'batch_omp')\n";
        return 2;
    }

    // Stamp identity fields that the planner can't know about.
    R.metrics.env_kind = a.env_kind;
    R.metrics.map_path = a.map_path;
    R.metrics.planner  = a.planner;

    // HW2-compatible log lines so existing scripts still parse us.
    std::cout << "VERTICES_GENERATED: " << R.metrics.vertices << std::endl;
    std::cout << "SUCCESS: "           << (R.metrics.success ? 1 : 0) << std::endl;
    std::cout << "ITERATIONS: "        << R.metrics.counters.iterations << std::endl;
    std::cout << "TIME_S: "            << R.metrics.total_time_s << std::endl;
    if (R.metrics.success) {
        std::cout << "PATH_COST: "                << R.metrics.path_cost << std::endl;
        std::cout << "PLAN_LENGTH: "              << R.metrics.plan_length << std::endl;
        std::cout << "TIME_TO_FIRST_SOLUTION_S: " << R.metrics.time_to_first_solution_s << std::endl;
        std::cout << "FIRST_SOLUTION_COST: "      << R.metrics.first_solution_cost << std::endl;
    }
    // Phase breakdown (human-readable summary on stdout).
    const auto& p = R.metrics.phase_times;
    std::cout << "PHASE_TIMES_S: sample=" << p.sample
              << " nearest=" << p.nearest
              << " near="    << p.near
              << " choose_parent=" << p.choose_parent
              << " rewire="  << p.rewire
              << " goal_check=" << p.goal_check
              << " densify=" << p.densify
              << " other="   << p.other
              << std::endl;
    std::cout << "CC_TIMES_S: config=" << R.metrics.cc_times.config_s
              << " edge="              << R.metrics.cc_times.edge_s << std::endl;
    std::cout << "CC_CALLS: config=" << R.metrics.counters.cc_config_calls
              << " edge="            << R.metrics.counters.cc_edge_calls << std::endl;

    if (R.metrics.success) {
        writeHW2Plan(a.map_path, R.dense_plan, a.output_path);
    }

    if (!a.metrics_json_path.empty()) {
        if (!R.metrics.writeJSON(a.metrics_json_path)) {
            std::cerr << "[main] failed to write metrics JSON: "
                      << a.metrics_json_path << "\n";
        }
    }
    if (!a.metrics_csv_path.empty()) {
        if (!R.metrics.appendCSV(a.metrics_csv_path)) {
            std::cerr << "[main] failed to append metrics CSV: "
                      << a.metrics_csv_path << "\n";
        }
    }

    if (!R.metrics.success) {
        std::cerr << "[main] planner failed to find a solution within budget.\n";
        return 1;
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr << "fatal: " << e.what() << "\n";
    return 1;
}

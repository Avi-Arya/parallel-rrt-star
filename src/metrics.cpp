#include "metrics.h"

#include <cstdio>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>

namespace rrtstar {
namespace {

std::string escapeJSON(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    for (char c : s) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (static_cast<unsigned char>(c) < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out += c;
                }
        }
    }
    return out;
}

std::string fmtDouble(double v) {
    std::ostringstream ss;
    // 17 significant digits round-trips for IEEE-754 double.
    ss << std::setprecision(17) << v;
    return ss.str();
}

bool fileExists(const std::string& path) {
    struct stat st{};
    return ::stat(path.c_str(), &st) == 0;
}

}  // namespace

bool Metrics::writeJSON(const std::string& path) const {
    std::ofstream f(path, std::ios::trunc);
    if (!f.is_open()) return false;

    auto kv = [&](const std::string& k, const std::string& v, bool last = false) {
        f << "    \"" << k << "\": " << v << (last ? "\n" : ",\n");
    };
    auto kvs = [&](const std::string& k, const std::string& v, bool last = false) {
        f << "    \"" << k << "\": \"" << escapeJSON(v) << "\""
          << (last ? "\n" : ",\n");
    };

    f << "{\n";
    kvs("env",      env_kind);
    kvs("map",      map_path);
    kv ("dim",      std::to_string(dim));
    kvs("planner",  planner);
    kv ("threads",  std::to_string(threads));
    kv ("seed",     std::to_string(seed));

    // config subobject
    f << "    \"config\": {";
    bool first = true;
    for (const auto& [k, v] : config) {
        if (!first) f << ",";
        f << "\n        \"" << k << "\": " << fmtDouble(v);
        first = false;
    }
    f << (first ? "" : "\n    ") << "},\n";

    kv("success",     success ? "true" : "false");
    kv("total_time_s", fmtDouble(total_time_s));
    kv("vertices",    std::to_string(vertices));
    kv("plan_length", std::to_string(plan_length));
    kv("path_cost",   fmtDouble(path_cost));
    kv("time_to_first_solution_s", fmtDouble(time_to_first_solution_s));
    kv("first_solution_cost",      fmtDouble(first_solution_cost));

    // phase times
    f << "    \"phase_times_s\": {\n";
    f << "        \"sample\":        " << fmtDouble(phase_times.sample)        << ",\n";
    f << "        \"nearest\":       " << fmtDouble(phase_times.nearest)       << ",\n";
    f << "        \"near\":          " << fmtDouble(phase_times.near)          << ",\n";
    f << "        \"choose_parent\": " << fmtDouble(phase_times.choose_parent) << ",\n";
    f << "        \"rewire\":        " << fmtDouble(phase_times.rewire)        << ",\n";
    f << "        \"goal_check\":    " << fmtDouble(phase_times.goal_check)    << ",\n";
    f << "        \"densify\":       " << fmtDouble(phase_times.densify)       << ",\n";
    f << "        \"other\":         " << fmtDouble(phase_times.other)         << "\n";
    f << "    },\n";

    // CC subtotals
    f << "    \"cc_times_s\": {\n";
    f << "        \"config\": " << fmtDouble(cc_times.config_s) << ",\n";
    f << "        \"edge\":   " << fmtDouble(cc_times.edge_s)   << "\n";
    f << "    },\n";

    // counters
    f << "    \"counters\": {\n";
    f << "        \"iterations\":            " << counters.iterations            << ",\n";
    f << "        \"samples_drawn\":         " << counters.samples_drawn         << ",\n";
    f << "        \"samples_valid\":         " << counters.samples_valid         << ",\n";
    f << "        \"nn_queries\":            " << counters.nn_queries            << ",\n";
    f << "        \"near_queries\":          " << counters.near_queries          << ",\n";
    f << "        \"near_set_total_size\":   " << counters.near_set_total_size   << ",\n";
    f << "        \"cc_config_calls\":       " << counters.cc_config_calls       << ",\n";
    f << "        \"cc_edge_calls\":         " << counters.cc_edge_calls         << ",\n";
    f << "        \"edges_added\":           " << counters.edges_added           << ",\n";
    f << "        \"rewires_applied\":       " << counters.rewires_applied       << ",\n";
    f << "        \"goal_connects_tried\":   " << counters.goal_connects_tried   << ",\n";
    f << "        \"goal_connects_ok\":      " << counters.goal_connects_ok      << "\n";
    f << "    },\n";

    // cost trace
    f << "    \"cost_trace\": [";
    for (size_t i = 0; i < cost_trace.size(); ++i) {
        if (i) f << ",";
        f << "\n        [" << fmtDouble(cost_trace[i].first) << ", "
          << fmtDouble(cost_trace[i].second) << "]";
    }
    f << (cost_trace.empty() ? "" : "\n    ") << "]\n";
    f << "}\n";
    return true;
}

bool Metrics::appendCSV(const std::string& path) const {
    bool exists = fileExists(path);
    std::ofstream f(path, std::ios::app);
    if (!f.is_open()) return false;

    if (!exists) {
        f << "env,map,dim,planner,threads,batch_size,intra_batch_rewire,seed,"
             "success,total_time_s,vertices,plan_length,path_cost,"
             "time_to_first_solution_s,first_solution_cost,"
             "t_sample,t_nearest,t_near,t_choose_parent,t_rewire,t_goal_check,t_densify,t_other,"
             "cc_config_time_s,cc_edge_time_s,"
             "iterations,samples_drawn,samples_valid,nn_queries,near_queries,"
             "near_set_total_size,cc_config_calls,cc_edge_calls,edges_added,"
             "rewires_applied,goal_connects_tried,goal_connects_ok\n";
    }

    auto q = [](const std::string& s) { return "\"" + s + "\""; };
    auto cfg_get = [&](const char* key, double dflt) -> double {
        auto it = config.find(key);
        return (it == config.end()) ? dflt : it->second;
    };
    const int batch_size_out = static_cast<int>(cfg_get("batch_size", 0.0));
    const int intra_rew_out  = static_cast<int>(cfg_get("intra_batch_rewire", 1.0));

    f << q(env_kind) << "," << q(map_path) << "," << dim << ","
      << q(planner) << "," << threads << ","
      << batch_size_out << "," << intra_rew_out << "," << seed << ","
      << (success ? 1 : 0) << "," << fmtDouble(total_time_s) << ","
      << vertices << "," << plan_length << "," << fmtDouble(path_cost) << ","
      << fmtDouble(time_to_first_solution_s) << "," << fmtDouble(first_solution_cost) << ","
      << fmtDouble(phase_times.sample) << ","
      << fmtDouble(phase_times.nearest) << ","
      << fmtDouble(phase_times.near) << ","
      << fmtDouble(phase_times.choose_parent) << ","
      << fmtDouble(phase_times.rewire) << ","
      << fmtDouble(phase_times.goal_check) << ","
      << fmtDouble(phase_times.densify) << ","
      << fmtDouble(phase_times.other) << ","
      << fmtDouble(cc_times.config_s) << ","
      << fmtDouble(cc_times.edge_s) << ","
      << counters.iterations << ","
      << counters.samples_drawn << ","
      << counters.samples_valid << ","
      << counters.nn_queries << ","
      << counters.near_queries << ","
      << counters.near_set_total_size << ","
      << counters.cc_config_calls << ","
      << counters.cc_edge_calls << ","
      << counters.edges_added << ","
      << counters.rewires_applied << ","
      << counters.goal_connects_tried << ","
      << counters.goal_connects_ok << "\n";
    return true;
}

}  // namespace rrtstar

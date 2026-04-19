#pragma once

#include <random>
#include <vector>

namespace rrtstar {

// Abstract configuration-space environment used by the planners.
// Concrete environments (arm, 3D maze, ...) implement this interface so the
// planners are environment-agnostic.
class Environment {
public:
    virtual ~Environment() = default;

    // Configuration-space dimensionality.
    virtual int dim() const = 0;

    // Single-configuration validity (collision / joint-limit check).
    virtual bool isValidConfig(const std::vector<double>& q) const = 0;

    // Edge validity via interpolated collision checking between a and b.
    // Implementations should discretize the edge and call isValidConfig on
    // each intermediate sample. An empty path on failure; otherwise the
    // interpolated waypoints (including a as the first and b as the last).
    virtual bool isValidEdge(const std::vector<double>& a,
                             const std::vector<double>& b,
                             std::vector<std::vector<double>>* interp_out = nullptr) const = 0;

    // Configuration-space distance (domain-appropriate metric).
    virtual double distance(const std::vector<double>& a,
                            const std::vector<double>& b) const = 0;

    // Steer `from` toward `to` by at most `eps` in the native metric.
    // Returns the new configuration.
    virtual std::vector<double> steer(const std::vector<double>& from,
                                      const std::vector<double>& to,
                                      double eps) const = 0;

    // Uniform random sample in the valid configuration domain (ignores
    // obstacles; the planner handles validity separately).
    virtual std::vector<double> sample(std::mt19937& rng) const = 0;

    // Unit-volume constant (Lebesgue measure of the sampling domain, or a
    // close analogue) used to size the RRT* near-ball radius per the
    // Karaman & Frazzoli formula. Implementations may return an empirical
    // value; the planner only needs an order-of-magnitude number.
    virtual double domainMeasure() const = 0;
};

}  // namespace rrtstar

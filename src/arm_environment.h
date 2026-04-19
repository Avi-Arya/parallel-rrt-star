#pragma once

#include <string>
#include <tuple>
#include <vector>

#include "environment.h"

namespace rrtstar {

// Planar N-link arm in a 2D occupancy grid -- the HW2 setup.
//
// Configuration: vector of N joint angles in [0, 2*pi).
// Distance metric: angle-wrapped Euclidean (shortest signed per-joint diff).
// Edge check: linear interpolation in joint space, per-sample arm-geometry
// check against the grid via Bresenham on each link.
class ArmEnvironment final : public Environment {
public:
    // Loads an HW2-format map file ("height H\nwidth W\n" followed by a grid
    // of 0/1 characters). `link_length_cells` is the length (in grid cells)
    // of each link; default 10 matches HW2. Throws std::runtime_error on failure.
    ArmEnvironment(const std::string& map_path, int num_dofs,
                   int link_length_cells = 10);
    ~ArmEnvironment() override;

    // Non-copyable; owns a heap-allocated map.
    ArmEnvironment(const ArmEnvironment&) = delete;
    ArmEnvironment& operator=(const ArmEnvironment&) = delete;

    int dim() const override { return num_dofs_; }

    bool isValidConfig(const std::vector<double>& q) const override;

    bool isValidEdge(const std::vector<double>& a,
                     const std::vector<double>& b,
                     std::vector<std::vector<double>>* interp_out) const override;

    double distance(const std::vector<double>& a,
                    const std::vector<double>& b) const override;

    std::vector<double> steer(const std::vector<double>& from,
                              const std::vector<double>& to,
                              double eps) const override;

    std::vector<double> sample(std::mt19937& rng) const override;

    double domainMeasure() const override;

    // Name of the map file this environment was loaded from (for logging).
    const std::string& mapPath() const { return map_path_; }

    // Raw dimensions (for visualizer output that needs them).
    int xSize() const { return x_size_; }
    int ySize() const { return y_size_; }

    // Interpolation step, in radians, used by isValidEdge. Exposed mainly so
    // the planner can reconstruct the dense plan with the same resolution.
    double interpStepRad() const { return kInterpStepRad; }

    // Link length in grid cells, as passed to the constructor.
    int linkLengthCells() const { return link_length_cells_; }

private:
    // Matches HW2's edge-check resolution (~1.1 deg).
    static constexpr double kInterpStepRad = 0.02;

    std::string map_path_;
    int num_dofs_ = 0;
    int link_length_cells_ = 10;
    double* map_ = nullptr;  // size x_size_ * y_size_, indexed map[y*W + x]
    int x_size_ = 0;
    int y_size_ = 0;
};

}  // namespace rrtstar

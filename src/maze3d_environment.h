#pragma once

#include <string>
#include <vector>

#include "environment.h"

namespace rrtstar {

// Point robot in a 3D voxel grid.
//
// Configuration: (x, y, z) in continuous coordinates; 1 unit == 1 voxel.
// Distance metric: Euclidean.
// Validity: the voxel containing floor(x, y, z) must be free (value 0).
// Edge check: linear interpolation with step <= half a voxel along the
// path, calling isValidConfig at each sample (plus the endpoints). This
// is a cheap conservative check that guarantees we don't skip through a
// 1-voxel-thick wall.
//
// Map file format (text, whitespace-agnostic):
//   xsize <X>
//   ysize <Y>
//   zsize <Z>
//   <X*Y*Z characters of '0' (free) or '1' (obstacle)>
//
// Layout: Z slices, each slice is Y rows of X columns, in the order
// slice[z=0] first, then z=1, ..., z=Z-1. Within a slice, row y=0 is
// first; within a row, column x=0 is first. Index formula:
//   voxel(x, y, z) -> ((z * Y) + y) * X + x
class Maze3DEnvironment final : public Environment {
public:
    // Loads a maze3d-format map file (see format above). Throws
    // std::runtime_error on failure.
    explicit Maze3DEnvironment(const std::string& map_path);
    ~Maze3DEnvironment() override;

    Maze3DEnvironment(const Maze3DEnvironment&) = delete;
    Maze3DEnvironment& operator=(const Maze3DEnvironment&) = delete;

    int dim() const override { return 3; }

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

    // Bookkeeping
    const std::string& mapPath() const { return map_path_; }
    int xSize() const { return x_size_; }
    int ySize() const { return y_size_; }
    int zSize() const { return z_size_; }

    // Interpolation step used by isValidEdge, in world units. Exposed so
    // the planner can rebuild the dense plan at the same resolution.
    double interpStep() const { return kInterpStep; }

private:
    // Half a voxel: conservative enough to never skip over a 1-voxel wall
    // regardless of direction.
    static constexpr double kInterpStep = 0.5;

    inline size_t idx(int x, int y, int z) const {
        return (static_cast<size_t>(z) * static_cast<size_t>(y_size_) +
                static_cast<size_t>(y)) * static_cast<size_t>(x_size_) +
               static_cast<size_t>(x);
    }

    inline bool voxelFree(int x, int y, int z) const {
        if (x < 0 || x >= x_size_ || y < 0 || y >= y_size_ ||
            z < 0 || z >= z_size_) {
            return false;
        }
        return grid_[idx(x, y, z)] == 0;
    }

    std::string map_path_;
    unsigned char* grid_ = nullptr;  // 0 = free, 1 = obstacle
    int x_size_ = 0;
    int y_size_ = 0;
    int z_size_ = 0;
};

}  // namespace rrtstar

#include "maze3d_environment.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <stdexcept>

namespace rrtstar {

// -------------------- Map loader (maze3d-format) -------------------------

static void loadMaze3DMap(const std::string& path, unsigned char** out_grid,
                          int* out_x, int* out_y, int* out_z) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) {
        throw std::runtime_error("Maze3DEnvironment: failed to open map file: " + path);
    }
    int X = 0, Y = 0, Z = 0;
    // Expect three header lines in any order amongst {xsize, ysize, zsize}.
    // For simplicity we require the standard ordering: xsize, ysize, zsize.
    if (std::fscanf(f, "xsize %d\nysize %d\nzsize %d\n", &X, &Y, &Z) != 3) {
        std::fclose(f);
        throw std::runtime_error("Maze3DEnvironment: invalid header (expected 'xsize/ysize/zsize') in " + path);
    }
    if (X <= 0 || Y <= 0 || Z <= 0) {
        std::fclose(f);
        throw std::runtime_error("Maze3DEnvironment: non-positive map dimensions in " + path);
    }
    size_t N = static_cast<size_t>(X) * Y * Z;
    unsigned char* grid = new unsigned char[N];
    size_t filled = 0;
    while (filled < N) {
        int c = std::fgetc(f);
        if (c == EOF) {
            std::fclose(f);
            delete[] grid;
            throw std::runtime_error("Maze3DEnvironment: premature EOF while reading voxels in " + path);
        }
        if (std::isspace(c)) continue;
        if (c == '0')      grid[filled++] = 0;
        else if (c == '1') grid[filled++] = 1;
        else {
            std::fclose(f);
            delete[] grid;
            throw std::runtime_error("Maze3DEnvironment: unexpected character in voxel data");
        }
    }
    std::fclose(f);
    *out_grid = grid;
    *out_x = X;
    *out_y = Y;
    *out_z = Z;
}

// -------------------- Maze3DEnvironment implementation -------------------

Maze3DEnvironment::Maze3DEnvironment(const std::string& map_path)
    : map_path_(map_path) {
    loadMaze3DMap(map_path, &grid_, &x_size_, &y_size_, &z_size_);
}

Maze3DEnvironment::~Maze3DEnvironment() {
    delete[] grid_;
}

bool Maze3DEnvironment::isValidConfig(const std::vector<double>& q) const {
    if (q.size() != 3) return false;
    // Continuous -> voxel via floor, clamped at the upper boundary.
    // We treat the valid domain as [0, X) x [0, Y) x [0, Z).
    int ix = static_cast<int>(std::floor(q[0]));
    int iy = static_cast<int>(std::floor(q[1]));
    int iz = static_cast<int>(std::floor(q[2]));
    return voxelFree(ix, iy, iz);
}

double Maze3DEnvironment::distance(const std::vector<double>& a,
                                   const std::vector<double>& b) const {
    double dx = a[0] - b[0];
    double dy = a[1] - b[1];
    double dz = a[2] - b[2];
    return std::sqrt(dx * dx + dy * dy + dz * dz);
}

std::vector<double> Maze3DEnvironment::steer(const std::vector<double>& from,
                                             const std::vector<double>& to,
                                             double eps) const {
    double d = distance(from, to);
    if (d <= eps || d == 0.0) return to;
    double f = eps / d;
    return {
        from[0] + f * (to[0] - from[0]),
        from[1] + f * (to[1] - from[1]),
        from[2] + f * (to[2] - from[2]),
    };
}

bool Maze3DEnvironment::isValidEdge(const std::vector<double>& a,
                                    const std::vector<double>& b,
                                    std::vector<std::vector<double>>* interp_out) const {
    double d = distance(a, b);
    int num_steps = std::max(1, static_cast<int>(std::ceil(d / kInterpStep)));

    if (interp_out) {
        interp_out->clear();
        interp_out->reserve(num_steps + 1);
        interp_out->push_back(a);
    }

    std::vector<double> step(3);
    for (int i = 1; i <= num_steps; ++i) {
        double frac = static_cast<double>(i) / num_steps;
        step[0] = a[0] + frac * (b[0] - a[0]);
        step[1] = a[1] + frac * (b[1] - a[1]);
        step[2] = a[2] + frac * (b[2] - a[2]);
        if (!isValidConfig(step)) {
            if (interp_out) interp_out->clear();
            return false;
        }
        if (interp_out) interp_out->push_back(step);
    }
    return true;
}

std::vector<double> Maze3DEnvironment::sample(std::mt19937& rng) const {
    // Uniform in [0, size) for each axis.
    std::uniform_real_distribution<double> ux(0.0, static_cast<double>(x_size_));
    std::uniform_real_distribution<double> uy(0.0, static_cast<double>(y_size_));
    std::uniform_real_distribution<double> uz(0.0, static_cast<double>(z_size_));
    return {ux(rng), uy(rng), uz(rng)};
}

double Maze3DEnvironment::domainMeasure() const {
    // Volume of the sampling cube.
    return static_cast<double>(x_size_) *
           static_cast<double>(y_size_) *
           static_cast<double>(z_size_);
}

}  // namespace rrtstar

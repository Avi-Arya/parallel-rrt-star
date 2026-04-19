#include "arm_environment.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>

namespace rrtstar {
namespace {

// -------- HW2-verbatim helpers (ported from planner.cpp) -----------------
// Keeping these internal to the arm environment ensures parity with the
// reference implementation and the HW2 verifier.

// Link length is supplied per-environment (see ArmEnvironment ctor).
// Kinematic helpers below take it as an explicit parameter.

inline int getMapIndex(int x, int y, int x_size, int /*y_size*/) {
    // Standard row-major layout: map[y*W + x] is the cell at column x,
    // row y in the map file. (Note: HW2's reference implementation stores
    // the map transposed -- map[y + x*W] -- which is inconsistent with
    // this indexing and fails silently on asymmetric maps. We fixed the
    // loader below to match this natural convention.)
    return y * x_size + x;
}

struct BresenhamParams {
    int X1, Y1, X2, Y2;
    int Increment;
    int UsingYIndex;
    int DeltaX, DeltaY;
    int DTerm;
    int IncrE, IncrNE;
    int XIndex, YIndex;
    int Flipped;
};

void contXY2Cell(double x, double y, unsigned short* pX, unsigned short* pY,
                 int x_size, int y_size) {
    *pX = static_cast<int>(x);
    if (x < 0) *pX = 0;
    if (*pX >= x_size) *pX = x_size - 1;

    *pY = static_cast<int>(y);
    if (y < 0) *pY = 0;
    if (*pY >= y_size) *pY = y_size - 1;
}

void getBresenhamParameters(int p1x, int p1y, int p2x, int p2y,
                            BresenhamParams* p) {
    p->UsingYIndex = 0;
    if (std::fabs(static_cast<double>(p2y - p1y) /
                  static_cast<double>(p2x - p1x)) > 1) {
        ++p->UsingYIndex;
    }
    if (p->UsingYIndex) {
        p->Y1 = p1x; p->X1 = p1y; p->Y2 = p2x; p->X2 = p2y;
    } else {
        p->X1 = p1x; p->Y1 = p1y; p->X2 = p2x; p->Y2 = p2y;
    }
    if ((p2x - p1x) * (p2y - p1y) < 0) {
        p->Flipped = 1;
        p->Y1 = -p->Y1;
        p->Y2 = -p->Y2;
    } else {
        p->Flipped = 0;
    }
    p->Increment = (p->X2 > p->X1) ? 1 : -1;
    p->DeltaX = p->X2 - p->X1;
    p->DeltaY = p->Y2 - p->Y1;
    p->IncrE = 2 * p->DeltaY * p->Increment;
    p->IncrNE = 2 * (p->DeltaY - p->DeltaX) * p->Increment;
    p->DTerm = (2 * p->DeltaY - p->DeltaX) * p->Increment;
    p->XIndex = p->X1;
    p->YIndex = p->Y1;
}

void getCurrentPoint(const BresenhamParams* p, int* x, int* y) {
    if (p->UsingYIndex) {
        *y = p->XIndex;
        *x = p->YIndex;
        if (p->Flipped) *x = -*x;
    } else {
        *x = p->XIndex;
        *y = p->YIndex;
        if (p->Flipped) *y = -*y;
    }
}

int getNextPoint(BresenhamParams* p) {
    if (p->XIndex == p->X2) return 0;
    p->XIndex += p->Increment;
    if (p->DTerm < 0 || (p->Increment < 0 && p->DTerm <= 0)) {
        p->DTerm += p->IncrE;
    } else {
        p->DTerm += p->IncrNE;
        p->YIndex += p->Increment;
    }
    return 1;
}

bool isValidLineSegment(double x0, double y0, double x1, double y1,
                        const double* map, int x_size, int y_size) {
    if (x0 < 0 || x0 >= x_size || x1 < 0 || x1 >= x_size ||
        y0 < 0 || y0 >= y_size || y1 < 0 || y1 >= y_size) {
        return false;
    }
    unsigned short nX0, nY0, nX1, nY1;
    contXY2Cell(x0, y0, &nX0, &nY0, x_size, y_size);
    contXY2Cell(x1, y1, &nX1, &nY1, x_size, y_size);

    BresenhamParams params;
    getBresenhamParameters(nX0, nY0, nX1, nY1, &params);
    int nX, nY;
    do {
        getCurrentPoint(&params, &nX, &nY);
        if (map[getMapIndex(nX, nY, x_size, y_size)] == 1) return false;
    } while (getNextPoint(&params));
    return true;
}

bool isValidArmConfigurationImpl(const double* angles, int num_dofs,
                                 int link_length_cells,
                                 const double* map, int x_size, int y_size) {
    double x0, y0, x1, y1;
    x1 = static_cast<double>(x_size) / 2.0;
    y1 = 0;
    for (int i = 0; i < num_dofs; ++i) {
        x0 = x1;
        y0 = y1;
        x1 = x0 + link_length_cells * std::cos(2.0 * M_PI - angles[i]);
        y1 = y0 - link_length_cells * std::sin(2.0 * M_PI - angles[i]);
        if (!isValidLineSegment(x0, y0, x1, y1, map, x_size, y_size)) {
            return false;
        }
    }
    return true;
}

inline double angularDiff(double a, double b) {
    double d = a - b;
    while (d > M_PI) d -= 2.0 * M_PI;
    while (d < -M_PI) d += 2.0 * M_PI;
    return d;
}

}  // namespace

// -------------------- Map loader (HW2-format) -----------------------------

static void loadHW2Map(const std::string& path, double** out_map,
                       int* out_x, int* out_y) {
    std::FILE* f = std::fopen(path.c_str(), "r");
    if (!f) {
        throw std::runtime_error("ArmEnvironment: failed to open map file: " + path);
    }
    int height = 0, width = 0;
    if (std::fscanf(f, "height %d\nwidth %d\n", &height, &width) != 2) {
        std::fclose(f);
        throw std::runtime_error("ArmEnvironment: invalid map header in " + path);
    }
    double* map = new double[static_cast<size_t>(height) * width];
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            char c = 0;
            do {
                if (std::fscanf(f, "%c", &c) != 1) {
                    std::fclose(f);
                    delete[] map;
                    throw std::runtime_error("ArmEnvironment: invalid map body in " + path);
                }
            } while (std::isspace(static_cast<unsigned char>(c)));
            // Natural row-major: map[y*width + x] = file[y][x], matches
            // getMapIndex(x, y) = y*width + x.
            map[y * width + x] = (c == '0') ? 0.0 : 1.0;
        }
    }
    std::fclose(f);
    *out_map = map;
    *out_x = width;
    *out_y = height;
}

// -------------------- ArmEnvironment implementation ----------------------

ArmEnvironment::ArmEnvironment(const std::string& map_path, int num_dofs,
                               int link_length_cells)
    : map_path_(map_path), num_dofs_(num_dofs),
      link_length_cells_(link_length_cells) {
    if (num_dofs <= 0) {
        throw std::invalid_argument("ArmEnvironment: num_dofs must be positive");
    }
    if (link_length_cells <= 0) {
        throw std::invalid_argument("ArmEnvironment: link_length_cells must be positive");
    }
    loadHW2Map(map_path, &map_, &x_size_, &y_size_);
}

ArmEnvironment::~ArmEnvironment() {
    delete[] map_;
}

bool ArmEnvironment::isValidConfig(const std::vector<double>& q) const {
    if (static_cast<int>(q.size()) != num_dofs_) return false;
    return isValidArmConfigurationImpl(q.data(), num_dofs_, link_length_cells_,
                                       map_, x_size_, y_size_);
}

double ArmEnvironment::distance(const std::vector<double>& a,
                                const std::vector<double>& b) const {
    double sq = 0.0;
    for (int i = 0; i < num_dofs_; ++i) {
        double d = angularDiff(a[i], b[i]);
        sq += d * d;
    }
    return std::sqrt(sq);
}

std::vector<double> ArmEnvironment::steer(const std::vector<double>& from,
                                          const std::vector<double>& to,
                                          double eps) const {
    std::vector<double> out = from;
    double d = distance(from, to);
    if (d <= eps) return to;

    double frac = eps / d;
    for (int i = 0; i < num_dofs_; ++i) {
        double diff = angularDiff(to[i], from[i]);
        double v = from[i] + frac * diff;
        while (v >= 2.0 * M_PI) v -= 2.0 * M_PI;
        while (v < 0.0) v += 2.0 * M_PI;
        out[i] = v;
    }
    return out;
}

bool ArmEnvironment::isValidEdge(const std::vector<double>& a,
                                 const std::vector<double>& b,
                                 std::vector<std::vector<double>>* interp_out) const {
    double d = distance(a, b);
    int num_steps = std::max(1, static_cast<int>(d / kInterpStepRad));

    if (interp_out) {
        interp_out->clear();
        interp_out->reserve(num_steps + 1);
        interp_out->push_back(a);
    }

    std::vector<double> step(num_dofs_);
    for (int i = 1; i <= num_steps; ++i) {
        double frac = static_cast<double>(i) / num_steps;
        for (int j = 0; j < num_dofs_; ++j) {
            double diff = angularDiff(b[j], a[j]);
            double v = a[j] + frac * diff;
            while (v >= 2.0 * M_PI) v -= 2.0 * M_PI;
            while (v < 0.0) v += 2.0 * M_PI;
            step[j] = v;
        }
        if (!isValidArmConfigurationImpl(step.data(), num_dofs_,
                                         link_length_cells_,
                                         map_, x_size_, y_size_)) {
            if (interp_out) interp_out->clear();
            return false;
        }
        if (interp_out) interp_out->push_back(step);
    }
    return true;
}

std::vector<double> ArmEnvironment::sample(std::mt19937& rng) const {
    std::uniform_real_distribution<double> u(0.0, 2.0 * M_PI);
    std::vector<double> q(num_dofs_);
    for (int i = 0; i < num_dofs_; ++i) q[i] = u(rng);
    return q;
}

double ArmEnvironment::domainMeasure() const {
    // Lebesgue measure of [0, 2*pi)^d is (2*pi)^d. Used to size the near
    // radius via gamma_RRTStar >= (2 * (1 + 1/d))^(1/d) *
    //                             (measure(X_free) / zeta_d)^(1/d).
    return std::pow(2.0 * M_PI, static_cast<double>(num_dofs_));
}

}  // namespace rrtstar

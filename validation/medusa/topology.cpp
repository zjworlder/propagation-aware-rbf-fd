#include <medusa/Medusa.hpp>
#include "annulus_modes.hpp"

#include <Eigen/SparseCore>
#include <Eigen/SparseLU>

#include <algorithm>
#include <array>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#endif

using namespace mm;  // NOLINT

namespace {

constexpr const char* kHeader = "id\tx\ty\tz\tboundary_tag\tnx\tny\tnz";
#ifndef MEDUSA_REVISION
#define MEDUSA_REVISION "unknown"
#endif
constexpr const char* kCommit = MEDUSA_REVISION;
constexpr double kGeometryTolerance = 1.0e-10;
constexpr double kVisibilityTolerance = 1.0e-12;
constexpr double kBackwardLimit = 1.0e-10;
constexpr double kAccuracyLimit = 1.0e-3;
constexpr double kGapLimit = 5.0e-5;
double hotspot_mu = 0.0;  // One explicitly bound parameter per process.
double moving_mu = 0.0;
double modes_c6 = 0.0, modes_c7 = 0.0;
bool is_annulus(const std::string& name) { return name == "E3" || name == "HOTSPOT" || name == "E3CONF"; }

using Clock = std::chrono::steady_clock;

struct Row {
    long long id;
    std::array<double, 3> x;
    std::string tag;
    std::array<double, 3> normal;
    bool boundary;
};

struct Physics {
    std::array<std::array<double, 3>, 3> K{};
    double f = 0.0;
    double g = 0.0;
};

struct SolveMetrics {
    double residual_l2 = 0.0;
    double backward_error = 0.0;
    int nonzeros = 0;
    double assembly_seconds = 0.0;
    double solve_seconds = 0.0;
    double backward_inf = 0.0;
    double boundary_inf = 0.0;
};

struct Query {
    int rule;
    std::size_t index;
    std::array<double, 3> x;
    double weight;
    double uh;
    double exact = std::numeric_limits<double>::quiet_NaN();
    std::vector<long long> support_ids{};
    std::vector<double> support_weights{};
};

std::vector<std::string> split_tabs(const std::string& line) {
    std::vector<std::string> fields;
    std::size_t begin = 0;
    while (true) {
        const std::size_t end = line.find('\t', begin);
        fields.push_back(line.substr(begin, end - begin));
        if (end == std::string::npos) break;
        begin = end + 1;
    }
    return fields;
}

long long parse_id(const std::string& value, int line) {
    std::size_t consumed = 0;
    long long result = 0;
    try {
        result = std::stoll(value, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error("line " + std::to_string(line) + ": invalid integer ID");
    }
    if (consumed != value.size()) {
        throw std::runtime_error("line " + std::to_string(line) + ": invalid integer ID");
    }
    return result;
}

double parse_number(const std::string& value, int line, const char* name) {
    std::size_t consumed = 0;
    double result = 0.0;
    try {
        result = std::stod(value, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error("line " + std::to_string(line) + ": invalid " + name);
    }
    if (consumed != value.size() || !std::isfinite(result)) {
        throw std::runtime_error("line " + std::to_string(line) + ": invalid " + name);
    }
    return result;
}

int parse_integer(const std::string& value, const std::string& name) {
    std::size_t consumed = 0;
    int result = 0;
    try {
        result = std::stoi(value, &consumed);
    } catch (const std::exception&) {
        throw std::runtime_error("invalid " + name);
    }
    if (consumed != value.size()) throw std::runtime_error("invalid " + name);
    return result;
}

std::map<std::string, std::string> parse_arguments(int argc, char** argv) {
    if (argc < 3 || argc % 2 == 0) {
        throw std::runtime_error("arguments must be named value pairs");
    }
    std::map<std::string, std::string> result;
    for (int index = 1; index < argc; index += 2) {
        const std::string name = argv[index];
        if (name.rfind("--", 0) != 0 || !result.emplace(name, argv[index + 1]).second) {
            throw std::runtime_error("invalid or duplicate argument " + name);
        }
    }
    return result;
}

const std::string& required(const std::map<std::string, std::string>& args,
                            const std::string& name) {
    const auto found = args.find(name);
    if (found == args.end()) throw std::runtime_error("missing required argument " + name);
    return found->second;
}

bool parse_bool(const std::string& value, const std::string& name) {
    if (value == "true") return true;
    if (value == "false") return false;
    throw std::runtime_error(name + " must be true or false");
}

void validate_identity(const std::string& value, const std::string& name) {
    if (value.empty()) throw std::runtime_error(name + " must not be empty");
    const std::string portable = "._:/+-";
    for (unsigned char character : value) {
        if (std::isalnum(character) == 0 && portable.find(character) == std::string::npos) {
            throw std::runtime_error(name + " contains a non-portable identity character");
        }
    }
}

std::pair<int, int> parse_pair(const std::string& value) {
    const auto comma = value.find(',');
    if (comma == std::string::npos || value.find(',', comma + 1) != std::string::npos) {
        throw std::runtime_error("quadrature pair must have form m,n");
    }
    return {parse_integer(value.substr(0, comma), "quadrature order"),
            parse_integer(value.substr(comma + 1), "quadrature order")};
}

double norm3(const std::array<double, 3>& value, int dimension) {
    double sum = 0.0;
    for (int axis = 0; axis < dimension; ++axis) sum += value[axis] * value[axis];
    return std::sqrt(sum);
}

double radius(const std::array<double, 3>& point) {
    return std::hypot(point[0], point[1]);
}

bool is_boundary_tag(const std::string& tag) {
    static const std::set<std::string> boundary_tags{
        "WALL", "FARFIELD", "BOUNDARY", "INNER_WALL", "OUTER_WALL"};
    return boundary_tags.count(tag) != 0;
}

std::vector<Row> read_geometry(const std::string& path, const std::string& case_id,
                               int dimension) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot open geometry input: " + path);
    std::string line;
    if (!std::getline(stream, line) || line != kHeader) {
        throw std::runtime_error("geometry header does not match the strict schema");
    }
    std::vector<Row> rows;
    std::set<long long> ids;
    std::set<std::tuple<double, double, double>> coordinates;
    for (int line_number = 2; std::getline(stream, line); ++line_number) {
        const auto fields = split_tabs(line);
        if (fields.size() != 8) {
            throw std::runtime_error("line " + std::to_string(line_number) +
                                     ": expected exactly 8 fields");
        }
        Row row;
        row.id = parse_id(fields[0], line_number);
        row.x = {parse_number(fields[1], line_number, "x"),
                 parse_number(fields[2], line_number, "y"),
                 parse_number(fields[3], line_number, "z")};
        row.tag = fields[4];
        row.normal = {parse_number(fields[5], line_number, "nx"),
                      parse_number(fields[6], line_number, "ny"),
                      parse_number(fields[7], line_number, "nz")};
        if (row.tag != "INTERIOR" && !is_boundary_tag(row.tag)) {
            throw std::runtime_error("unsupported boundary_tag " + row.tag);
        }
        row.boundary = row.tag != "INTERIOR";
        if (!ids.insert(row.id).second) throw std::runtime_error("duplicate geometry ID");
        if (!coordinates.emplace(row.x[0], row.x[1], row.x[2]).second) {
            throw std::runtime_error("duplicate geometry coordinates");
        }
        if (dimension == 2 && (row.x[2] != 0.0 || row.normal[2] != 0.0)) {
            throw std::runtime_error("2D geometry requires exact zero z and nz");
        }

        bool on_boundary = false;
        std::array<double, 3> expected{0.0, 0.0, 0.0};
        if (is_annulus(case_id)) {
            const double r = radius(row.x);
            if (!(r >= 0.3 - kGeometryTolerance && r <= 1.0 + kGeometryTolerance)) {
                throw std::runtime_error("E3 coordinate outside the closed annulus");
            }
            const bool inner = std::abs(r - 0.3) <= kGeometryTolerance;
            const bool outer = std::abs(r - 1.0) <= kGeometryTolerance;
            on_boundary = inner || outer;
            if (on_boundary) {
                const double sign = inner ? -1.0 : 1.0;
                expected = {sign * row.x[0] / r, sign * row.x[1] / r, 0.0};
            }
        } else {
            for (int axis = 0; axis < dimension; ++axis) {
                if (row.x[axis] < -kGeometryTolerance ||
                    row.x[axis] > 1.0 + kGeometryTolerance) {
                    throw std::runtime_error("coordinate outside the closed unit box");
                }
                if (std::abs(row.x[axis]) <= kGeometryTolerance) {
                    expected[axis] -= 1.0;
                    on_boundary = true;
                }
                if (std::abs(row.x[axis] - 1.0) <= kGeometryTolerance) {
                    expected[axis] += 1.0;
                    on_boundary = true;
                }
            }
            if (on_boundary) {
                const double expected_norm = norm3(expected, dimension);
                for (int axis = 0; axis < dimension; ++axis) expected[axis] /= expected_norm;
            }
        }
        if (row.boundary != on_boundary) {
            throw std::runtime_error("boundary_tag is inconsistent with selected domain");
        }
        if (row.boundary) {
            if (std::abs(norm3(row.normal, dimension) - 1.0) > kGeometryTolerance) {
                throw std::runtime_error("boundary normal must have unit length");
            }
            for (int axis = 0; axis < dimension; ++axis) {
                if (std::abs(row.normal[axis] - expected[axis]) > kGeometryTolerance) {
                    throw std::runtime_error("boundary normal violates outward convention");
                }
            }
        } else if (norm3(row.normal, dimension) > kGeometryTolerance) {
            throw std::runtime_error("interior normal must be zero");
        }
        rows.push_back(row);
    }
    if (rows.empty()) throw std::runtime_error("geometry must contain at least one node");
    const auto boundary_count = std::count_if(
        rows.begin(), rows.end(), [](const Row& row) { return row.boundary; });
    if (boundary_count == 0 || boundary_count == static_cast<long>(rows.size())) {
        throw std::runtime_error("geometry requires both interior and boundary nodes");
    }
    return rows;
}

Physics physical_source(const std::string& case_id, const std::array<double, 3>& x,
                        bool boundary) {
    Physics result;
    if (case_id == "E1") {
        result.K[0][0] = result.K[1][1] = 1.0;
        const double u = std::sin(M_PI * x[0]) * std::sin(M_PI * x[1]);
        result.f = 2.0 * M_PI * M_PI * u;
        result.g = 0.0;
    } else if (case_id == "E2" || case_id == "E2MOVING") {
        const double angle = 35.0 * M_PI / 180.0;
        const double cosine = std::cos(angle);
        const double sine = std::sin(angle);
        result.K[0][0] = 10.0 * cosine * cosine + sine * sine;
        result.K[1][1] = 10.0 * sine * sine + cosine * cosine;
        result.K[0][1] = result.K[1][0] = 9.0 * cosine * sine;
        const std::array<double, 2> normal{std::cos(15.0 * M_PI / 180.0),
                                           std::sin(15.0 * M_PI / 180.0)};
        const double s = (normal[0] * (x[0] - 0.5) + normal[1] * (x[1] - 0.5)) / 0.08 - (case_id == "E2MOVING" ? moving_mu : 0.0);
        const double value = std::tanh(s);
        const double nkn = normal[0] * (result.K[0][0] * normal[0] +
                                        result.K[0][1] * normal[1]) +
                           normal[1] * (result.K[1][0] * normal[0] +
                                        result.K[1][1] * normal[1]);
        result.f = 2.0 * nkn / (0.08 * 0.08) * value * (1.0 - value * value);
        result.g = boundary ? value : 0.0;
    } else if (case_id == "E3") {
        result.K[0][0] = result.K[1][1] = 1.0;
        const double r = radius(x);
        const double cos2theta = (x[0] * x[0] - x[1] * x[1]) / (r * r);
        result.f = (3.9 / r - 1.2 / (r * r)) * cos2theta;
        result.g = 0.0;
    } else if (case_id == "E3CONF") {
        result.K[0][0] = result.K[1][1] = 1.0;
        result.f = annulus_modes::forcing(x[0], x[1], modes_c6, modes_c7);
        result.g = 0.0;
    } else if (case_id == "HOTSPOT") {
        result.K[0][0] = result.K[1][1] = 1.0;
        const double r = radius(x);
        const double angle = M_PI * hotspot_mu / 3.0;
        const double dot = x[0] * std::cos(angle) + x[1] * std::sin(angle);
        const double g = (r - 0.3) * (1.0 - r);
        result.f = std::exp(4.0 * (dot - 1.0)) *
                   (4.0 - 1.3 / r - 8.0 * (1.3 - 2.0 * r) * dot / r - 16.0 * g);
        result.g = 0.0;
    } else if (case_id == "E4") {
        result.K[0][0] = 1.0;
        result.K[1][1] = 2.0;
        result.K[2][2] = 5.0;
        const double dx = x[0] - 0.35;
        const double dy = x[1] - 0.55;
        const double dz = x[2] - 0.4;
        const double value = std::exp(-80.0 * dx * dx - 320.0 * dy * dy - 160.0 * dz * dz);
        result.f = (3040.0 - 25600.0 * dx * dx - 819200.0 * dy * dy -
                    512000.0 * dz * dz) * value;
        result.g = boundary ? value : 0.0;
    } else {
        throw std::runtime_error("unsupported case");
    }
    if (!std::isfinite(result.f) || !std::isfinite(result.g)) {
        throw std::runtime_error("non-finite independently constructed physical source");
    }
    return result;
}

double evaluator_truth(const std::string& case_id, const std::array<double, 3>& x) {
    if (case_id == "E1") return std::sin(M_PI * x[0]) * std::sin(M_PI * x[1]);
    if (case_id == "E2" || case_id == "E2MOVING") {
        const double projection = std::cos(15.0 * M_PI / 180.0) * (x[0] - 0.5) +
                                  std::sin(15.0 * M_PI / 180.0) * (x[1] - 0.5);
        return std::tanh(projection / 0.08 - (case_id == "E2MOVING" ? moving_mu : 0.0));
    }
    if (case_id == "E3") {
        const double r = radius(x);
        const double cos2theta = (x[0] * x[0] - x[1] * x[1]) / (r * r);
        return (r - 0.3) * (1.0 - r) * cos2theta;
    }
    if (case_id == "E3CONF") return annulus_modes::truth(x[0], x[1], modes_c6, modes_c7);
    if (case_id == "HOTSPOT") {
        const double r = radius(x);
        const double angle = M_PI * hotspot_mu / 3.0;
        const double dot = x[0] * std::cos(angle) + x[1] * std::sin(angle);
        return (r - 0.3) * (1.0 - r) * std::exp(4.0 * (dot - 1.0));
    }
    if (case_id == "E4") {
        const double dx = x[0] - 0.35;
        const double dy = x[1] - 0.55;
        const double dz = x[2] - 0.4;
        return std::exp(-80.0 * dx * dx - 320.0 * dy * dy - 160.0 * dz * dz);
    }
    throw std::runtime_error("unsupported evaluator case");
}

bool segment_visible_in_annulus(const std::array<double, 3>& a,
                                const std::array<double, 3>& b) {
    const double vx = b[0] - a[0];
    const double vy = b[1] - a[1];
    const double length2 = vx * vx + vy * vy;
    double t = 0.0;
    if (length2 > 0.0) t = -(a[0] * vx + a[1] * vy) / length2;
    t = std::max(0.0, std::min(1.0, t));
    const double closest_x = a[0] + t * vx;
    const double closest_y = a[1] + t * vy;
    return std::hypot(closest_x, closest_y) >= 0.3 - kVisibilityTolerance;
}

std::vector<int> select_support(const std::vector<Row>& rows,
                                const std::array<double, 3>& center, int support,
                                int dimension, bool annulus, bool stable_id = false) {
    std::vector<std::pair<double, int>> candidates;
    candidates.reserve(rows.size());
    for (int index = 0; index < static_cast<int>(rows.size()); ++index) {
        if (annulus && !segment_visible_in_annulus(center, rows[index].x)) continue;
        double distance2 = 0.0;
        for (int axis = 0; axis < dimension; ++axis) {
            const double delta = rows[index].x[axis] - center[axis];
            distance2 += delta * delta;
        }
        candidates.emplace_back(distance2, index);
    }
    std::sort(candidates.begin(), candidates.end(),
              [&](const auto& left, const auto& right) {
                  return left.first < right.first ||
                         (left.first == right.first && (stable_id ? rows[left.second].id < rows[right.second].id : left.second < right.second));
              });
    if (static_cast<int>(candidates.size()) < support) {
        throw std::runtime_error("visible support count is smaller than the fixed support size");
    }
    std::vector<int> selected;
    selected.reserve(support);
    for (int item = 0; item < support; ++item) selected.push_back(candidates[item].second);
    return selected;
}

template <typename Vec>
Vec make_vec(const std::array<double, 3>& point) {
    Vec result;
    for (int axis = 0; axis < Vec::dim; ++axis) result[axis] = point[axis];
    return result;
}

template <typename Vec>
std::vector<Vec> support_points(const std::vector<Row>& rows,
                                const std::vector<int>& indexes) {
    std::vector<Vec> result;
    result.reserve(indexes.size());
    for (int index : indexes) result.push_back(make_vec<Vec>(rows[index].x));
    return result;
}

void ensure_create_only(const std::string& path);
void validate_hotspot_paths(const std::map<std::string, std::string>& args, bool probe, bool q6_e3conf) {
    namespace fs = std::filesystem;
    std::vector<std::string> names{"--input"};
    if (probe) names.push_back("--probe-output");
    else {
        if (args.count("--raw-nodefield")) names.emplace_back("--raw-nodefield");
        if (q6_e3conf) for (const char* name : {"--initial-nodefield", "--initial-metrics", "--refinement-metrics", "--corrected-nodefield", "--final-metrics", "--query-weights"}) names.emplace_back(name);
        for (const char* name : {"--matrix", "--rhs", "--physical-support", "--nodefield",
                                  "--state-seal", "--queries", "--query-support", "--evaluation", "--metadata"})
            names.emplace_back(name);
    }
    const auto ascii_fold = [](const fs::path& value) {
        std::string text = value.generic_u8string();
        for (char& ch : text) {
            const unsigned char c = static_cast<unsigned char>(ch);
            if (c > 127) throw std::runtime_error("HOTSPOT paths must be ASCII");
            if (c >= 'A' && c <= 'Z') ch = static_cast<char>(c + ('a' - 'A'));
        }
        return text;
    };
    std::vector<fs::path> paths;
    for (const auto& name : names) {
        const fs::path supplied = required(args, name);
        (void)ascii_fold(supplied);
        fs::path path = fs::weakly_canonical(fs::absolute(supplied));
        const std::string folded = ascii_fold(path);
        for (const auto& other : paths) {
            bool same = folded == ascii_fold(other);
            std::error_code ec;
            if (fs::exists(path) && fs::exists(other)) same = same || fs::equivalent(path, other, ec);
            if (ec) throw std::runtime_error("cannot compare HOTSPOT paths");
            if (same) throw std::runtime_error("HOTSPOT input/output paths alias");
        }
        paths.push_back(std::move(path));
    }
}


template <typename Vec>
Eigen::VectorXd solve_system(const std::vector<Row>& rows, const std::string& case_id,
                             int degree, int support, SolveMetrics& metrics, const std::map<std::string, std::string>& args) {
    constexpr int dimension = Vec::dim;
    if (support > static_cast<int>(rows.size())) {
        throw std::runtime_error("support exceeds geometry node count");
    }
    const auto assembly_start = Clock::now();
    using Approximation = RBFFD<Polyharmonic<double, 5>, Vec, ScaleToClosest>;
    Approximation approximation{Polyharmonic<double, 5>(), Monomials<Vec>(degree)};
    if (approximation.requiredSupportSize() >= support) {
        throw std::runtime_error("support must exceed the monomial basis dimension");
    }
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(rows.size() * static_cast<std::size_t>(support));
    std::vector<std::vector<int>> physical_support(rows.size());
    Eigen::VectorXd rhs(static_cast<int>(rows.size()));
    rhs.setZero();
    const bool annulus = is_annulus(case_id);
    for (int row_index = 0; row_index < static_cast<int>(rows.size()); ++row_index) {
        const Row& row = rows[row_index];
        if (row.boundary) {
            triplets.emplace_back(row_index, row_index, 1.0);
            rhs[row_index] = physical_source(case_id, row.x, true).g;
            continue;
        }
        const auto support_indexes =
            select_support(rows, row.x, support, dimension, annulus, case_id == "HOTSPOT" || case_id == "E3CONF");
        physical_support[row_index] = support_indexes;
        const auto positions = support_points<Vec>(rows, support_indexes);
        approximation.compute(make_vec<Vec>(row.x), positions);
        const Physics physics = physical_source(case_id, row.x, false);
        Eigen::VectorXd weights = Eigen::VectorXd::Zero(support);
        for (int axis = 0; axis < dimension; ++axis) {
            weights -= physics.K[axis][axis] *
                       approximation.getShape(Der2<dimension>(axis, axis));
            for (int other = axis + 1; other < dimension; ++other) {
                weights -= 2.0 * physics.K[axis][other] *
                           approximation.getShape(Der2<dimension>(axis, other));
            }
        }
        if (!weights.allFinite()) throw std::runtime_error("non-finite Medusa operator weights");
        for (int local = 0; local < support; ++local) {
            triplets.emplace_back(row_index, support_indexes[local], weights[local]);
        }
        rhs[row_index] = physics.f;
    }
    Eigen::SparseMatrix<double> matrix(static_cast<int>(rows.size()),
                                       static_cast<int>(rows.size()));
    matrix.setFromTriplets(triplets.begin(), triplets.end());
    matrix.makeCompressed();
    metrics.assembly_seconds =
        std::chrono::duration<double>(Clock::now() - assembly_start).count();
    metrics.nonzeros = static_cast<int>(matrix.nonZeros());
    if (case_id == "HOTSPOT" || case_id == "E2MOVING" || case_id == "E3CONF") {
        const auto matrix_path = required(args, "--matrix");
        const auto rhs_path = required(args, "--rhs");
        const auto supports_path = required(args, "--physical-support");
        ensure_create_only(matrix_path); ensure_create_only(rhs_path); ensure_create_only(supports_path);
        std::ofstream m(matrix_path), b(rhs_path), sp(supports_path);
        if (!m || !b || !sp) throw std::runtime_error("cannot create physical snapshots");
        m << "row_id\tcol_id\tvalue\n" << std::setprecision(17);
        b << "id\trhs\n" << std::setprecision(17);
        sp << "center_id\tsupport_id\n";
        for (int k = 0; k < matrix.outerSize(); ++k)
            for (Eigen::SparseMatrix<double>::InnerIterator it(matrix, k); it; ++it)
                m << rows[it.row()].id << '\t' << rows[it.col()].id << '\t' << it.value() << '\n';
        for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
            b << rows[i].id << '\t' << rhs[i] << '\n';
            for (int j : physical_support[i]) sp << rows[i].id << '\t' << rows[j].id << '\n';
        }
        if (!m || !b || !sp) throw std::runtime_error("failed writing physical snapshots");
    }

    const auto solve_start = Clock::now();
    const bool q6_e3conf = case_id == "E3CONF" && dimension == 2 && degree == 6 && support == 56;
    Eigen::SparseLU<Eigen::SparseMatrix<double>> solver;
    Eigen::VectorXd solution;
    // The original matrix and RHS above remain the exported system and the
    // sole residual-gate reference. Only q6 E3CONF is solved by eliminating
    // prescribed boundary unknowns before the one factorization.
    std::vector<int> reduced_index(rows.size(), -1);
    std::vector<int> free_rows;
    if (q6_e3conf) {
        if (!rhs.allFinite() || matrix.rows() != static_cast<int>(rows.size()) || matrix.cols() != matrix.rows())
            throw std::runtime_error("invalid E3CONF full matrix or RHS");
        std::set<long long> seen_ids;
        int boundary_count = 0;
        for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
            if (!seen_ids.insert(rows[i].id).second || rows[i].boundary != is_boundary_tag(rows[i].tag))
                throw std::runtime_error("invalid or duplicate E3CONF boundary IDs/tags");
            if (rows[i].boundary) {
                ++boundary_count;
                // E3CONF prescribes homogeneous Dirichlet data and the existing
                // downstream restoration has that same exact value.
                if (rhs[i] != 0.0) throw std::runtime_error("unexpected E3CONF boundary value");
            } else {
                reduced_index[i] = static_cast<int>(free_rows.size());
                free_rows.push_back(i);
            }
        }
        if (boundary_count == 0 || free_rows.empty()) throw std::runtime_error("empty E3CONF boundary or interior");
        std::vector<int> boundary_diagonal(rows.size(), 0);
        std::vector<Eigen::Triplet<double>> reduced_triplets;
        Eigen::VectorXd reduced_rhs(static_cast<int>(free_rows.size()));
        for (int i = 0; i < static_cast<int>(free_rows.size()); ++i) reduced_rhs[i] = rhs[free_rows[i]];
        for (int col = 0; col < matrix.outerSize(); ++col) {
            for (Eigen::SparseMatrix<double>::InnerIterator it(matrix, col); it; ++it) {
                const int i = it.row(), j = it.col();
                if (!std::isfinite(it.value())) throw std::runtime_error("non-finite E3CONF matrix");
                if (rows[i].boundary) {
                    if (j != i || it.value() != 1.0) throw std::runtime_error("boundary row is not identity");
                    ++boundary_diagonal[i];
                } else if (rows[j].boundary) {
                    reduced_rhs[reduced_index[i]] -= it.value() * rhs[j];
                } else {
                    reduced_triplets.emplace_back(reduced_index[i], reduced_index[j], it.value());
                }
            }
        }
        for (int i = 0; i < static_cast<int>(rows.size()); ++i)
            if (rows[i].boundary && boundary_diagonal[i] != 1) throw std::runtime_error("boundary row is not identity");
        if (!reduced_rhs.allFinite()) throw std::runtime_error("non-finite reduced E3CONF RHS");
        Eigen::SparseMatrix<double> reduced_matrix(static_cast<int>(free_rows.size()), static_cast<int>(free_rows.size()));
        reduced_matrix.setFromTriplets(reduced_triplets.begin(), reduced_triplets.end());
        reduced_matrix.makeCompressed();
        solver.compute(reduced_matrix);
        if (solver.info() != Eigen::Success) throw std::runtime_error("reduced SparseLU factorization failed");
        const Eigen::VectorXd reduced_solution = solver.solve(reduced_rhs);
        if (solver.info() != Eigen::Success || !reduced_solution.allFinite()) throw std::runtime_error("reduced SparseLU solve failed");
        solution = rhs; // exactly prescribed values on boundary
        for (int i = 0; i < static_cast<int>(free_rows.size()); ++i) solution[free_rows[i]] = reduced_solution[i];
    } else {
        solver.compute(matrix);
        if (solver.info() != Eigen::Success) throw std::runtime_error("SparseLU factorization failed");
        solution = solver.solve(rhs);
        if (solver.info() != Eigen::Success) throw std::runtime_error("SparseLU solve failed");
    }
    if (!solution.allFinite()) throw std::runtime_error("SparseLU returned a non-finite field");

    bool refinement_applied = false;
    auto inf_residual_metrics = [&](const Eigen::VectorXd& state) {
        Eigen::VectorXd sums = Eigen::VectorXd::Zero(matrix.rows());
        for (int k = 0; k < matrix.outerSize(); ++k)
            for (Eigen::SparseMatrix<double>::InnerIterator it(matrix, k); it; ++it)
                sums[it.row()] += std::abs(it.value());
        const double raw = (matrix * state - rhs).lpNorm<Eigen::Infinity>();
        const double denom = sums.maxCoeff() * state.lpNorm<Eigen::Infinity>() + rhs.lpNorm<Eigen::Infinity>();
        const double back = denom == 0.0 ? (raw == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()) : raw / denom;
        if (!state.allFinite() || !std::isfinite(raw) || !std::isfinite(denom) || !std::isfinite(back))
            throw std::runtime_error("non-finite E3CONF q6 state/residual");
        return std::pair<double,double>{raw, back};
    };
    std::pair<double,double> initial_metrics{};
    if (q6_e3conf) {
        const auto path = required(args, "--initial-nodefield");
        ensure_create_only(path);
        std::ofstream out(path);
        if (!out) throw std::runtime_error("cannot create initial field");
        out << "id\tu\n" << std::setprecision(17);
        for (int i = 0; i < solution.size(); ++i) out << rows[i].id << '\t' << solution[i] << '\n';
        out.flush();
        if (!out) throw std::runtime_error("failed writing initial field");
        initial_metrics = inf_residual_metrics(solution);
        const auto metric_path = required(args, "--initial-metrics");
        ensure_create_only(metric_path);
        std::ofstream metrics_out(metric_path);
        if (!metrics_out) throw std::runtime_error("cannot create initial metrics");
        metrics_out << std::setprecision(17) << "{\n  \"raw_inf\": " << initial_metrics.first
                    << ",\n  \"backward_inf\": " << initial_metrics.second << "\n}\n";
        metrics_out.flush();
        if (!metrics_out) throw std::runtime_error("failed writing initial metrics");
        if (initial_metrics.second > 1e-10) throw std::runtime_error("E3CONF q6 initial backward error exceeds 1e-10");
    }

    // E3CONF q6 uses the reviewed at-most-one refinement policy; legacy paths remain unchanged.
    const Eigen::VectorXd raw_residual = rhs - matrix * solution;
    double raw_bnd = 0.0;
    for (int i = 0; i < static_cast<int>(rows.size()); ++i)
        if (rows[i].boundary) raw_bnd = std::max(raw_bnd, std::abs(solution[i] - rhs[i]));
    if (!q6_e3conf || initial_metrics.first > 1e-10) {
    Eigen::VectorXd correction;
    if (q6_e3conf) {
        Eigen::VectorXd reduced_residual(static_cast<int>(free_rows.size()));
        for (int i = 0; i < static_cast<int>(free_rows.size()); ++i) reduced_residual[i] = raw_residual[free_rows[i]];
        if (!reduced_residual.allFinite()) throw std::runtime_error("non-finite reduced refinement RHS");
        const Eigen::VectorXd reduced_correction = solver.solve(reduced_residual);
        if (solver.info() != Eigen::Success || !reduced_correction.allFinite()) throw std::runtime_error("E3CONF q6 refinement failed");
        correction = Eigen::VectorXd::Zero(static_cast<int>(rows.size()));
        for (int i = 0; i < static_cast<int>(free_rows.size()); ++i) correction[free_rows[i]] = reduced_correction[i];
        solution += correction;
        // Reassert prescribed boundary bytes, including after refinement.
        for (int i = 0; i < static_cast<int>(rows.size()); ++i) if (rows[i].boundary) solution[i] = rhs[i];
        refinement_applied = true;
    } else {
        correction = solver.solve(raw_residual);
        if (solver.info() == Eigen::Success && correction.allFinite()) {
        Eigen::VectorXd candidate = solution + correction;
        if (candidate.allFinite()) {
            const double cand_res = (rhs - matrix * candidate).norm();
            double cand_bnd = 0.0;
            for (int i = 0; i < static_cast<int>(rows.size()); ++i)
                if (rows[i].boundary) cand_bnd = std::max(cand_bnd, std::abs(candidate[i] - rhs[i]));
            if (cand_res <= raw_residual.norm() && cand_bnd <= raw_bnd) {
                solution = candidate;
            }
        }
        }
    }
    }
    if (case_id == "E3CONF") {
        const Eigen::VectorXd raw = solution;
        const auto path = required(args, "--raw-nodefield");
        ensure_create_only(path);
        std::ofstream stream(path);
        if (!stream) throw std::runtime_error("cannot create raw state");
        stream << "id\tu\n" << std::setprecision(17);
        for (int i = 0; i < raw.size(); ++i) stream << rows[i].id << '\t' << raw[i] << '\n';
        stream.flush();
        if (!stream) throw std::runtime_error("failed writing raw state");
        Eigen::VectorXd sums = Eigen::VectorXd::Zero(matrix.rows());
        for (int k=0; k<matrix.outerSize(); ++k)
            for (Eigen::SparseMatrix<double>::InnerIterator it(matrix,k); it; ++it)
                sums[it.row()] += std::abs(it.value());
        const double norm = sums.maxCoeff();
        const double raw_abs = (matrix * raw - rhs).lpNorm<Eigen::Infinity>();
        const double raw_denom = norm * raw.lpNorm<Eigen::Infinity>() + rhs.lpNorm<Eigen::Infinity>();
        const double raw_normalized = raw_denom == 0 ? (raw_abs == 0 ? 0 : std::numeric_limits<double>::infinity()) : raw_abs/raw_denom;
        if (q6_e3conf) {
            const auto path = required(args, "--refinement-metrics");
            ensure_create_only(path);
            std::ofstream out(path);
            if (!out) throw std::runtime_error("cannot create refinement metrics");
            out << "{\n  \"refinement_attempted\": " << (initial_metrics.first > 1e-10 ? "true" : "false")
                << ",\n  \"refinement_applied\": " << (refinement_applied ? "true" : "false") << "\n}\n";
            out.flush();
            if (!out) throw std::runtime_error("failed writing refinement metrics");
        }
        if (!std::isfinite(norm) || !std::isfinite(raw_abs) || !std::isfinite(raw_denom) || !std::isfinite(raw_normalized) || raw_abs > 1e-10 || raw_normalized > 1e-10)
            throw std::runtime_error("E3CONF raw residual exceeds contract");
        for (int i=0; i<raw.size(); ++i) if (rows[i].boundary) solution[i] = q6_e3conf ? rhs[i] : 0.0;
        if (q6_e3conf) {
            const auto path = required(args, "--corrected-nodefield");
            ensure_create_only(path);
            std::ofstream out(path);
            if (!out) throw std::runtime_error("cannot create corrected field");
            out << "id\tu\n" << std::setprecision(17);
            for (int i = 0; i < solution.size(); ++i) out << rows[i].id << '\t' << solution[i] << '\n';
            out.flush();
            if (!out) throw std::runtime_error("failed writing corrected field");
        }
        const double delta = (solution - raw).lpNorm<Eigen::Infinity>();
        const double corrected_abs = (matrix * solution - rhs).lpNorm<Eigen::Infinity>();
        const double corrected_denom = norm * solution.lpNorm<Eigen::Infinity>() + rhs.lpNorm<Eigen::Infinity>();
        const double corrected_normalized = corrected_denom == 0 ? (corrected_abs == 0 ? 0 : std::numeric_limits<double>::infinity()) : corrected_abs/corrected_denom;
        if (!std::isfinite(delta) || delta > 1e-9 || !std::isfinite(corrected_denom) || !std::isfinite(corrected_normalized) || corrected_normalized > 1e-10)
            throw std::runtime_error("E3CONF boundary correction exceeds contract");
    }
    if (q6_e3conf) {
        const auto final_metrics = inf_residual_metrics(solution);
        const auto path = required(args, "--final-metrics");
        ensure_create_only(path);
        std::ofstream out(path);
        if (!out) throw std::runtime_error("cannot create final metrics");
        out << std::setprecision(17) << "{\n  \"initial_raw_inf\": " << initial_metrics.first
            << ",\n  \"initial_backward_inf\": " << initial_metrics.second
            << ",\n  \"refinement_applied\": " << (refinement_applied ? "true" : "false")
            << ",\n  \"final_raw_inf\": " << final_metrics.first
            << ",\n  \"final_backward_inf\": " << final_metrics.second << "\n}\n";
        out.flush();
        if (!out) throw std::runtime_error("failed writing final metrics");
        if (final_metrics.first > 1e-10 || final_metrics.second > 1e-10)
            throw std::runtime_error("E3CONF q6 final residual exceeds 1e-10");
    }
    metrics.solve_seconds = std::chrono::duration<double>(Clock::now() - solve_start).count();
    const Eigen::VectorXd residual = matrix * solution - rhs;
    metrics.residual_l2 = residual.norm();
    const double denominator = matrix.norm() * solution.norm() + rhs.norm();
    metrics.backward_error = denominator > 0.0 ? metrics.residual_l2 / denominator
                                                : metrics.residual_l2;
    if (!std::isfinite(metrics.residual_l2) || !std::isfinite(metrics.backward_error) ||
        metrics.backward_error > kBackwardLimit) {
        throw std::runtime_error("linear backward error exceeds fixed 1e-10 limit");
    }
    if (case_id == "HOTSPOT" || case_id == "E2MOVING" || case_id == "E3CONF") {
        Eigen::VectorXd row_sums = Eigen::VectorXd::Zero(matrix.rows());
        for (int k = 0; k < matrix.outerSize(); ++k)
            for (Eigen::SparseMatrix<double>::InnerIterator it(matrix, k); it; ++it)
                row_sums[it.row()] += std::abs(it.value());
        const double denom = row_sums.maxCoeff() * solution.lpNorm<Eigen::Infinity>() + rhs.lpNorm<Eigen::Infinity>();
        const double nr = residual.lpNorm<Eigen::Infinity>();
        metrics.backward_inf = denom == 0.0 ? (nr == 0.0 ? 0.0 : std::numeric_limits<double>::infinity()) : nr / denom;
        for (int i = 0; i < static_cast<int>(rows.size()); ++i)
            if (rows[i].boundary) metrics.boundary_inf = std::max(metrics.boundary_inf, std::abs(solution[i] - rhs[i]));
        if (!std::isfinite(denom) || !std::isfinite(metrics.backward_inf) || !std::isfinite(metrics.boundary_inf) || metrics.backward_inf > kBackwardLimit || metrics.boundary_inf > kBackwardLimit)
            throw std::runtime_error("infinity backward error or boundary exceeds 1e-10");
    }
    return solution;
}

std::pair<std::vector<double>, std::vector<double>> gauss_legendre(int order, double lower,
                                                                   double upper) {
    if (order <= 0) throw std::runtime_error("quadrature order must be positive");
    std::vector<double> nodes(order);
    std::vector<double> weights(order);
    const int half = (order + 1) / 2;
    for (int index = 0; index < half; ++index) {
        double root = std::cos(M_PI * (index + 0.75) / (order + 0.5));
        double derivative = 0.0;
        for (int iteration = 0; iteration < 100; ++iteration) {
            double p0 = 1.0;
            double p1 = root;
            for (int degree = 2; degree <= order; ++degree) {
                const double next = ((2.0 * degree - 1.0) * root * p1 -
                                     (degree - 1.0) * p0) /
                                    degree;
                p0 = p1;
                p1 = next;
            }
            derivative = order * (root * p1 - p0) / (root * root - 1.0);
            const double update = p1 / derivative;
            root -= update;
            if (std::abs(update) <= 2.0e-15) break;
            if (iteration == 99) throw std::runtime_error("Gauss-Legendre root did not converge");
        }
        const double midpoint = 0.5 * (lower + upper);
        const double scale = 0.5 * (upper - lower);
        const double weight = scale * 2.0 / ((1.0 - root * root) * derivative * derivative);
        nodes[index] = midpoint - scale * root;
        nodes[order - 1 - index] = midpoint + scale * root;
        weights[index] = weight;
        weights[order - 1 - index] = weight;
    }
    return {nodes, weights};
}

template <typename Vec>
double reconstruct(const std::vector<Row>& rows, const Eigen::VectorXd& solution,
                   const std::array<double, 3>& point, int degree, int support,
                   bool annulus, bool stable_id = false, std::vector<long long>* recorded = nullptr,
                   std::vector<double>* recorded_weights = nullptr) {
    using Approximation = RBFFD<Polyharmonic<double, 5>, Vec, ScaleToClosest>;
    const auto indexes = select_support(rows, point, support, Vec::dim, annulus, stable_id);
    if (recorded) for (int index : indexes) recorded->push_back(rows[index].id);
    const auto positions = support_points<Vec>(rows, indexes);
    Approximation approximation{Polyharmonic<double, 5>(), Monomials<Vec>(degree)};
    approximation.compute(make_vec<Vec>(point), positions);
    const Eigen::VectorXd weights = approximation.getShape();
    if (!weights.allFinite()) throw std::runtime_error("non-finite query reconstruction weights");
    if (recorded_weights) for (int local = 0; local < support; ++local) recorded_weights->push_back(weights[local]);
    double value = 0.0;
    for (int local = 0; local < support; ++local) value += weights[local] * solution[indexes[local]];
    if (!std::isfinite(value)) throw std::runtime_error("non-finite reconstructed query value");
    return value;
}

template <typename Vec>
void append_queries(std::vector<Query>& queries, int order, const std::string& case_id,
                    const std::vector<Row>& rows, const Eigen::VectorXd& solution,
                    int degree, int support) {
    const bool annulus = is_annulus(case_id);
    std::size_t query_index = 0;
    if (annulus) {
        const auto radial = gauss_legendre(order, 0.3, 1.0);
        const auto angular = gauss_legendre(order, 0.0, 2.0 * M_PI);
        for (int ir = 0; ir < order; ++ir) {
            for (int it = 0; it < order; ++it) {
                const double r = radial.first[ir];
                const double theta = angular.first[it];
                const std::array<double, 3> point{r * std::cos(theta), r * std::sin(theta), 0.0};
                Query query{order, query_index++, point, radial.second[ir] * angular.second[it] * r, 0.0};
                query.uh = reconstruct<Vec>(rows, solution, point, degree, support, true,
                                            case_id == "HOTSPOT" || case_id == "E3CONF", (case_id == "HOTSPOT" || case_id == "E3CONF") ? &query.support_ids : nullptr,
                                            (case_id == "E3CONF" && degree == 6 && support == 56) ? &query.support_weights : nullptr);
                queries.push_back(std::move(query));
            }
        }
        return;
    }
    const auto axis = gauss_legendre(order, 0.0, 1.0);
    if constexpr (Vec::dim == 2) {
        for (int ix = 0; ix < order; ++ix) {
            for (int iy = 0; iy < order; ++iy) {
                const std::array<double, 3> point{axis.first[ix], axis.first[iy], 0.0};
                Query query{order, query_index++, point, axis.second[ix] * axis.second[iy], 0.0};
                query.uh = reconstruct<Vec>(rows, solution, point, degree, support, false, false,
                                             case_id == "E2MOVING" ? &query.support_ids : nullptr);
                queries.push_back(std::move(query));
            }
        }
    } else {
        for (int ix = 0; ix < order; ++ix) {
            for (int iy = 0; iy < order; ++iy) {
                for (int iz = 0; iz < order; ++iz) {
                    const std::array<double, 3> point{axis.first[ix], axis.first[iy], axis.first[iz]};
                    queries.push_back({order, query_index++, point,
                                       axis.second[ix] * axis.second[iy] * axis.second[iz],
                                       reconstruct<Vec>(rows, solution, point, degree, support, false)});
                }
            }
        }
    }
}

void ensure_create_only(const std::string& path) {
    std::ifstream existing(path);
    if (existing.good()) throw std::runtime_error("refusing to overwrite existing output: " + path);
}

void write_nodefield(const std::string& path, const std::vector<Row>& rows,
                     const Eigen::VectorXd& solution) {
    ensure_create_only(path);
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot create nodefield output");
    stream << "id\tu\n" << std::setprecision(17);
    for (int index = 0; index < solution.size(); ++index) {
        stream << rows[index].id << '\t' << solution[index] << '\n';
    }
    if (!stream) throw std::runtime_error("failed writing nodefield output");
}

std::uint64_t field_seal(const std::vector<Row>& rows, const Eigen::VectorXd& solution,
                         const std::string& source_seal) {
    std::ostringstream payload;
    payload << std::setprecision(17) << source_seal << '\n';
    for (int index = 0; index < solution.size(); ++index) {
        payload << rows[index].id << '\t' << solution[index] << '\n';
    }
    std::uint64_t hash = 1469598103934665603ULL;
    for (unsigned char byte : payload.str()) {
        hash ^= byte;
        hash *= 1099511628211ULL;
    }
    return hash;
}

void write_state_seal(const std::string& path, const std::vector<Row>& rows,
                      const Eigen::VectorXd& solution, const std::string& case_id,
                      const std::string& source_seal) {
    ensure_create_only(path);
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot create state seal output");
    std::string identity = source_seal;
    if (case_id == "E2MOVING") {
        std::ostringstream encoded;
        encoded << std::setprecision(17) << moving_mu;
        identity += "|E2MOVING|mu=" + encoded.str();
    }
    if (case_id == "E3CONF") {
        std::ostringstream encoded;
        encoded << std::setprecision(17) << modes_c6 << "," << modes_c7;
        identity += "|E3CONF|c6,c7=" + encoded.str();
    }
    stream << "{\n  \"case_id\": \"" << case_id << "\",\n"
           << "  \"source_seal\": \"" << source_seal << "\",\n"
           << (case_id == "E2MOVING" ? "  \"field_identity_scope\": \"source_seal|E2MOVING|mu=<17-digit-value>\",\n" : "")
           << (case_id == "E3CONF" ? "  \"field_identity_scope\": \"source_seal|E3CONF|c6,c7=<17-digit-values>\",\n" : "")
           << "  \"field_seal\": \"meshless-sequence-checksum-v1:" << std::hex
           << field_seal(rows, solution, identity) << std::dec << "\",\n"
           << "  \"written_before_truth\": true\n}\n";
    if (!stream) throw std::runtime_error("failed writing state seal output");
}

std::optional<std::size_t> peak_rss_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters{};
    counters.cb = sizeof(counters);
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) {
        return std::nullopt;
    }
    return static_cast<std::size_t>(counters.PeakWorkingSetSize);
#else
    struct rusage usage {};
    if (getrusage(RUSAGE_SELF, &usage) != 0) throw std::runtime_error("getrusage failed");
#ifdef __APPLE__
    return static_cast<std::size_t>(usage.ru_maxrss);
#else
    return static_cast<std::size_t>(usage.ru_maxrss) * 1024U;
#endif
#endif
}

double evaluate_rule(std::vector<Query>& queries, int order, const std::string& case_id) {
    double squared_error = 0.0;
    for (Query& query : queries) {
        if (query.rule != order) continue;
        query.exact = evaluator_truth(case_id, query.x);
        const double error = query.uh - query.exact;
        squared_error += query.weight * error * error;
    }
    if (!std::isfinite(squared_error) || squared_error < 0.0) {
        throw std::runtime_error("non-finite weighted error");
    }
    return std::sqrt(squared_error);
}

void write_queries(const std::string& path, const std::vector<Query>& queries) {
    ensure_create_only(path);
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot create query output");
    stream << "rule\tindex\tx\ty\tz\tweight\tu_h\tu_exact\n" << std::setprecision(17);
    for (const Query& query : queries) {
        stream << query.rule << '\t' << query.index << '\t' << query.x[0] << '\t'
               << query.x[1] << '\t' << query.x[2] << '\t' << query.weight << '\t'
               << query.uh << '\t' << query.exact << '\n';
    }
    if (!stream) throw std::runtime_error("failed writing query output");
}

void write_evaluation(const std::string& path, bool development, int first_order,
                      int second_order, double first_error, double second_error,
                      bool ran_q79, double q79_error, const std::string& status) {
    ensure_create_only(path);
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot create evaluation output");
    stream << std::setprecision(17)
           << "{\n  \"development\": " << (development ? "true" : "false") << ",\n"
           << "  \"norm\": \"absolute_weighted_L2\",\n"
           << "  \"errors\": {\"Q" << first_order << "\": " << first_error
           << ", \"Q" << second_order << "\": " << second_error;
    if (ran_q79) stream << ", \"Q79\": " << q79_error;
    stream << "},\n  \"gap\": " << std::abs(first_error - second_error) << ",\n"
           << "  \"q79_triggered\": " << (ran_q79 ? "true" : "false") << ",\n"
           << "  \"status\": \"" << status << "\"\n}\n";
    if (!stream) throw std::runtime_error("failed writing evaluation output");
}

void write_metadata(const std::string& path, const std::string& case_id, int dimension,
                    int degree, int support, int nodes, const std::string& source_run,
                    const std::string& geometry_id, const std::string& source_seal,
                    const SolveMetrics& metrics, double query_seconds, double truth_seconds,
                    double total_seconds, std::optional<std::size_t> peak_rss) {
    ensure_create_only(path);
    const int monomials = dimension == 2 ? (degree == 4 ? 15 : 28)
                                          : (degree == 4 ? 35 : 84);
    std::ofstream stream(path);
    if (!stream) throw std::runtime_error("cannot create metadata output");
    stream << std::setprecision(17)
           << "{\n  \"solver\": \"Medusa\",\n"
           << "  \"medusa_version\": \"1.2.1\",\n"
           << "  \"medusa_commit\": \"" << kCommit << "\",\n"
           << "  \"case_id\": \"" << case_id << "\",\n"
           << "  \"dimension\": " << dimension << ",\n"
           << "  \"source_run_id\": \"" << source_run << "\",\n"
           << "  \"geometry_id\": \"" << geometry_id << "\",\n"
           << "  \"source_seal\": \"" << source_seal << "\",\n"
           << "  \"degree\": " << degree << ",\n"
           << "  \"support\": " << support << ",\n"
           << "  \"phs_order\": 5,\n"
           << "  \"scaling\": \"ScaleToClosest\",\n"
           << "  \"nodes\": " << nodes << ",\n"
           << "  \"monomials\": " << monomials << ",\n"
           << "  \"matrix_nonzeros\": " << metrics.nonzeros << ",\n"
           << "  \"residual_l2\": " << metrics.residual_l2 << ",\n"
           << "  \"backward_error\": " << metrics.backward_error << ",\n"
           << "  \"backward_denominator\": \"frobenius_A_times_l2_u_plus_l2_rhs\",\n"
           ;
    if (case_id == "E3CONF") stream
           << "  \"sample_role\": \"" << (degree == 6 && support == 56 ? "EXPOSED_DEVELOPMENT" : "PREDECLARED_VALIDATION_CANDIDATE") << "\",\n"
           << "  \"backward_inf\": " << metrics.backward_inf << ",\n"
           << "  \"boundary_inf\": " << metrics.boundary_inf << ",\n"
           << "  \"coefficient_c6\": " << modes_c6 << ",\n"
           << "  \"coefficient_c7\": " << modes_c7 << ",\n";
    if (case_id == "HOTSPOT") stream
           << "  \"backward_inf\": " << metrics.backward_inf << ",\n"
           << "  \"boundary_inf\": " << metrics.boundary_inf << ",\n"
           << "  \"hotspot_mu\": " << hotspot_mu << ",\n";
    if (case_id == "E2MOVING") stream
           << "  \"backward_inf\": " << metrics.backward_inf << ",\n"
           << "  \"boundary_inf\": " << metrics.boundary_inf << ",\n"
           << "  \"moving_mu\": " << moving_mu << ",\n";
    stream << "  \"finite\": true,\n"
           << "  \"algorithm_peak_rss_bytes_before_truth\": ";
    if (peak_rss) stream << *peak_rss;
    else stream << "null";
    stream << ",\n";
#ifdef _WIN32
    stream << "  \"algorithm_peak_rss_status\": \"" << (peak_rss ? "AVAILABLE" : "UNKNOWN") << "\",\n"
           << "  \"algorithm_peak_rss_scope\": \"process peak working set bytes before truth; not job peak\",\n";
#endif
    stream << "  \"timings_seconds\": {\"assembly\": " << metrics.assembly_seconds
           << ", \"solve\": " << metrics.solve_seconds << ", \"query\": "
           << query_seconds << ", \"truth\": " << truth_seconds << ", \"total\": "
           << total_seconds << "}\n}\n";
    if (!stream) throw std::runtime_error("failed writing metadata output");
}

template <typename Vec>
int run_solve(const std::map<std::string, std::string>& args, const std::vector<Row>& rows,
              const std::string& case_id, int degree, int support, bool development,
              std::pair<int, int> quadrature_pair) {
    const auto total_start = Clock::now();
    SolveMetrics metrics;
    const Eigen::VectorXd solution =
        solve_system<Vec>(rows, case_id, degree, support, metrics, args);
    write_nodefield(required(args, "--nodefield"), rows, solution);

    const auto query_start = Clock::now();
    std::vector<Query> queries;
    append_queries<Vec>(queries, quadrature_pair.first, case_id, rows, solution, degree, support);
    append_queries<Vec>(queries, quadrature_pair.second, case_id, rows, solution, degree, support);
    double query_seconds = std::chrono::duration<double>(Clock::now() - query_start).count();

    // The source and field state is sealed before evaluator_truth is called for the first time.
    write_state_seal(required(args, "--state-seal"), rows, solution, case_id,
                     required(args, "--source-seal"));
    const auto peak_rss = peak_rss_bytes();
    double truth_seconds = 0.0;
    const auto evaluate_timed = [&](int order) {
        const auto started = Clock::now();
        const double error = evaluate_rule(queries, order, case_id);
        truth_seconds += std::chrono::duration<double>(Clock::now() - started).count();
        return error;
    };
    const double first_error = evaluate_timed(quadrature_pair.first);
    const double second_error = evaluate_timed(quadrature_pair.second);
    bool ran_q79 = false;
    double q79_error = 0.0;
    std::string status = "DEVELOPMENT_ONLY";
    if (!development) {
        const bool base_failed = first_error > kAccuracyLimit || second_error > kAccuracyLimit;
        if (std::abs(first_error - second_error) > kGapLimit) {
            ran_q79 = true;
            const auto q79_query_start = Clock::now();
            append_queries<Vec>(queries, 79, case_id, rows, solution, degree, support);
            query_seconds +=
                std::chrono::duration<double>(Clock::now() - q79_query_start).count();
            q79_error = evaluate_timed(79);
            if (base_failed || q79_error > kAccuracyLimit) {
                status = "FAIL";
            } else if (std::abs(q79_error - second_error) <= kGapLimit) {
                status = "PASS";
            } else {
                status = "EVALUATION_UNRESOLVED";
            }
        } else {
            status = base_failed ? "FAIL" : "PASS";
        }
    }
    write_queries(required(args, "--queries"), queries);
    if (case_id == "HOTSPOT" || case_id == "E2MOVING" || case_id == "E3CONF") {
        const auto path = required(args, "--query-support");
        ensure_create_only(path);
        std::ofstream out(path);
        if (!out) throw std::runtime_error("cannot create query support output");
        out << "rule\tindex\tsupport_id\n";
        for (const auto& q : queries) for (auto id : q.support_ids)
            out << q.rule << '\t' << q.index << '\t' << id << '\n';
        if (!out) throw std::runtime_error("failed writing query support output");
    }
    if (case_id == "E3CONF" && degree == 6 && support == 56) {
        const auto path = required(args, "--query-weights");
        ensure_create_only(path);
        std::ofstream out(path);
        if (!out) throw std::runtime_error("cannot create query weights");
        out << "rule\tindex\tsupport_id\tweight\n" << std::setprecision(17);
        for (const auto& q : queries) {
            if (q.support_ids.size() != 56 || q.support_weights.size() != 56)
                throw std::runtime_error("incomplete q6 query evidence");
            for (std::size_t j=0; j<q.support_ids.size(); ++j)
                out << q.rule << '\t' << q.index << '\t' << q.support_ids[j] << '\t' << q.support_weights[j] << '\n';
        }
        out.flush();
        if (!out) throw std::runtime_error("failed writing query weights");
    }
    write_evaluation(required(args, "--evaluation"), development, quadrature_pair.first,
                     quadrature_pair.second, first_error, second_error, ran_q79, q79_error,
                     status);
    const double total_seconds =
        std::chrono::duration<double>(Clock::now() - total_start).count();
    write_metadata(required(args, "--metadata"), case_id, Vec::dim, degree, support,
                   static_cast<int>(rows.size()), required(args, "--source-run"),
                   required(args, "--geometry-id"), required(args, "--source-seal"), metrics,
                   query_seconds, truth_seconds, total_seconds, peak_rss);
    std::cout << std::setprecision(17) << "case=" << case_id << " nodes=" << rows.size()
              << " degree=" << degree << " support=" << support
              << " backward_error=" << metrics.backward_error << " Q"
              << quadrature_pair.first << "=" << first_error << " Q"
              << quadrature_pair.second << "=" << second_error << " status=" << status
              << '\n';
    return (case_id == "HOTSPOT" || case_id == "E2MOVING" || case_id == "E3CONF") && (status == "FAIL" || status == "EVALUATION_UNRESOLVED") ? 1 : 0;
}

void run_probe(const std::map<std::string, std::string>& args, const std::vector<Row>& rows,
               const std::string& case_id, int dimension, int degree, int support) {
    const auto& output = required(args, "--probe-output");
    ensure_create_only(output);
    const std::array<double, 3> sample =
        is_annulus(case_id) ? std::array<double, 3>{0.65, 0.0, 0.0}
        : case_id == "E2" ? std::array<double, 3>{0.6, 0.4, 0.0}
        : dimension == 3  ? std::array<double, 3>{0.35, 0.55, 0.4}
                          : std::array<double, 3>{0.5, 0.5, 0.0};
    const Physics physics = physical_source(case_id, sample, false);
    const auto rule = gauss_legendre(5, is_annulus(case_id) ? 0.3 : 0.0, 1.0);
    double weight_sum = 0.0;
    for (double weight : rule.second) weight_sum += weight;
    int visible = static_cast<int>(rows.size());
    if (is_annulus(case_id)) {
        visible = 0;
        for (const Row& row : rows) {
            if (segment_visible_in_annulus(sample, row.x)) ++visible;
        }
    }
    const int monomials = dimension == 2 ? (degree == 4 ? 15 : 28)
                                          : (degree == 4 ? 35 : 84);
    std::ofstream stream(output);
    stream << std::setprecision(17)
           << "{\n  \"case_id\": \"" << case_id << "\",\n"
           << "  \"dimension\": " << dimension << ",\n"
           << "  \"degree\": " << degree << ",\n"
           << "  \"support\": " << support << ",\n"
           << "  \"monomials\": " << monomials << ",\n"
           << "  \"sample_f\": " << physics.f << ",\n"
           << "  \"sample_truth\": " << evaluator_truth(case_id, sample) << ",\n"
           << "  \"q5_axis_weight_sum\": " << weight_sum << ",\n"
           << "  \"visible_nodes_from_sample\": " << visible << ",\n"
           << "  \"principal_solve\": false\n}\n";
    if (!stream) throw std::runtime_error("failed writing probe output");
}

}  // namespace

int main(int argc, char** argv) {
    try {
        const auto args = parse_arguments(argc, argv);
        const std::string case_id = required(args, "--case");
        const int dimension = parse_integer(required(args, "--dimension"), "dimension");
        const int degree = parse_integer(required(args, "--degree"), "degree");
        const int support = parse_integer(required(args, "--support"), "support");
        if ((case_id == "E4") != (dimension == 3) || dimension < 2 || dimension > 3) {
            throw std::runtime_error("case and dimension are inconsistent");
        }
        const bool valid_pair = dimension == 2
                                    ? ((degree == 4 && support == 35) ||
                                       (degree == 6 && support == 56))
                                    : ((degree == 4 && support == 70) ||
                                       (degree == 6 && support == 168));
        if (!valid_pair && !(case_id == "E3CONF" && dimension == 2 && degree == 4 && support == 28)) throw std::runtime_error("unsupported dimension/degree/support pair");
        if (case_id == "E3CONF") {
            if (dimension != 2 || !((degree == 4 && support == 28) || (degree == 6 && support == 56))) throw std::runtime_error("E3CONF requires 2D q4/28 or q6/56");
            modes_c6 = parse_number(required(args, "--c6"), 0, "c6");
            modes_c7 = parse_number(required(args, "--c7"), 0, "c7");
            if (!((modes_c6 == 1.0 && (modes_c7 == 0.0 || modes_c7 == 1.0 || modes_c7 == -1.0)) || (modes_c6 == 0.0 && modes_c7 == 1.0))) throw std::runtime_error("unsupported E3CONF coefficient pair");
        }
        if (case_id == "HOTSPOT") {
            if (dimension != 2 || degree != 4 || support != 35) throw std::runtime_error("HOTSPOT requires 2D q4/35");
            hotspot_mu = parse_number(required(args, "--mu"), 0, "mu");
            if (hotspot_mu < -1.0 || hotspot_mu > 1.0) throw std::runtime_error("HOTSPOT mu outside [-1,1]");
        }
        if (case_id == "E2MOVING") {
            if (dimension != 2 || degree != 6 || support != 56) throw std::runtime_error("E2MOVING requires 2D q6/56");
            moving_mu = parse_number(required(args, "--mu"), 0, "mu");
            if (moving_mu < -1.0 || moving_mu > 1.0) throw std::runtime_error("E2MOVING mu outside [-1,1]");
        }
        for (const std::string& name : {"--source-run", "--geometry-id", "--source-seal"}) {
            if (case_id == "E2MOVING" || case_id == "E3CONF") validate_identity(required(args, name), name);
            if (args.count(name) != 0) validate_identity(required(args, name), name);
        }
        const auto probe = args.find("--probe");
        const bool probe_enabled = probe != args.end() && parse_bool(probe->second, "--probe");
        if (case_id == "E3CONF" && !probe_enabled) (void)required(args, "--raw-nodefield");
        const bool q6_e3conf = case_id == "E3CONF" && dimension == 2 && degree == 6 && support == 56;
        if (q6_e3conf) {
            if (required(args, "--geometry-id") != "2e4b87e54ac1cdc733c06e831c0be04cb37de938951986b020d1d6d11b3c8887" ||
                required(args, "--source-seal") != "1808e0fb7508535679e3a63afd94017fd56551b4f1e0245dbb81d13c0c7115d5")
                throw std::runtime_error("E3CONF q6 geometry or selection identity differs");
        }
        if (q6_e3conf) {
            if (probe_enabled) throw std::runtime_error("E3CONF q6 requires nonprobe mode");
            if (parse_bool(required(args, "--development"), "--development") ||
                parse_pair(required(args, "--quadrature-pair")) != std::make_pair(43, 57))
                throw std::runtime_error("E3CONF q6 requires formal Q43/Q57");
        }
        if (case_id == "HOTSPOT" || case_id == "E2MOVING" || case_id == "E3CONF") validate_hotspot_paths(args, probe_enabled, q6_e3conf);
        const auto rows = read_geometry(required(args, "--input"), case_id, dimension);
        if (probe_enabled) {
            run_probe(args, rows, case_id, dimension, degree, support);
            return 0;
        }
        const bool development = parse_bool(required(args, "--development"), "--development");
        const auto quadrature_pair = parse_pair(required(args, "--quadrature-pair"));
        if (development && quadrature_pair != std::make_pair(5, 7)) {
            throw std::runtime_error("development solve requires exactly Q5/Q7");
        }
        if (!development && quadrature_pair != std::make_pair(43, 57)) {
            throw std::runtime_error("formal solve requires exactly Q43/Q57");
        }
        return dimension == 2
                   ? run_solve<Vec2d>(args, rows, case_id, degree, support, development,
                                      quadrature_pair)
                   : run_solve<Vec3d>(args, rows, case_id, degree, support, development,
                                      quadrature_pair);
    } catch (const std::exception& error) {
        std::cerr << "medusa_route_ab: " << error.what() << '\n';
        return 2;
    }
}

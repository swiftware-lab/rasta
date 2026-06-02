#include "utils.hpp"

#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <yaml-cpp/yaml.h>

// ---------------------------------------------------------------------------
// MatrixMarket parsers
// ---------------------------------------------------------------------------

Eigen::SparseMatrix<double> parse_mm_sparse(const std::string& mm) {
    std::istringstream ss(mm);
    std::string line;

    // Skip comment lines beginning with '%'
    while (std::getline(ss, line)) {
        size_t start = line.find_first_not_of(" \t\r\n");
        if (start == std::string::npos || line[start] == '%') continue;
        break;
    }

    int rows, cols, nnz;
    std::istringstream(line) >> rows >> cols >> nnz;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(nnz);

    int r, c;
    double v;
    while (ss >> r >> c >> v) {
        --r; --c;
        if (r < 0 || r >= rows || c < 0 || c >= cols) {
            throw std::out_of_range(
                "Index (" + std::to_string(r + 1) + ", " + std::to_string(c + 1) +
                ") out of range for " + std::to_string(rows) + "x" + std::to_string(cols) + " matrix");
        }
        if (v != 0.0)
            triplets.emplace_back(r, c, v);
    }

    Eigen::SparseMatrix<double> mat(rows, cols);
    mat.setFromTriplets(triplets.begin(), triplets.end());
    mat.makeCompressed();
    return mat;
}

Eigen::VectorXd parse_mm_vector(const std::string& mm) {
    std::istringstream ss(mm);
    std::string line;

    while (std::getline(ss, line)) {
        size_t start = line.find_first_not_of(" \t");
        if (start == std::string::npos || line[start] == '%') continue;
        break;
    }

    int rows, cols;
    std::istringstream(line) >> rows >> cols;

    Eigen::VectorXd vec(rows);
    for (int i = 0; i < rows; ++i) {
        if (!(ss >> vec(i)))
            throw std::runtime_error(
                "Unexpected end of MatrixMarket array data at index " + std::to_string(i));
    }
    return vec;
}

// ---------------------------------------------------------------------------
// YAML loader
// ---------------------------------------------------------------------------

static std::string strip_quotes(std::string s) {
    if (!s.empty() && s.front() == '\'') s = s.substr(1);
    if (!s.empty() && s.back()  == '\'') s.pop_back();
    return s;
}

void load_qp_problem(const std::string&           file_name,
                     Eigen::SparseMatrix<double>& H,
                     Eigen::VectorXd&             q,
                     Eigen::SparseMatrix<double>& A,
                     Eigen::VectorXd&             b,
                     Eigen::SparseMatrix<double>& C,
                     Eigen::VectorXd&             d)
{
    YAML::Node cfg = YAML::LoadFile(file_name);

    if (!cfg["Quadratic"]) throw std::runtime_error("Missing 'Quadratic' in YAML.");
    if (!cfg["Linear"])    throw std::runtime_error("Missing 'Linear' in YAML.");

    H = parse_mm_sparse(strip_quotes(cfg["Quadratic"].as<std::string>()));
    q = parse_mm_vector(strip_quotes(cfg["Linear"].as<std::string>()));

    if (H.cols() != q.size())
        throw std::runtime_error("Dimension mismatch between Quadratic and Linear blocks.");

    if (cfg["Equality"] && cfg["Equality bounds"]) {
        A = parse_mm_sparse(strip_quotes(cfg["Equality"].as<std::string>()));
        b = parse_mm_vector(strip_quotes(cfg["Equality bounds"].as<std::string>()));
    } else {
        A.resize(0, H.cols());
        b.resize(0);
    }

    if (cfg["Inequality"] && cfg["Inequality u-bounds"]) {
        C = parse_mm_sparse(strip_quotes(cfg["Inequality"].as<std::string>()));
        d = parse_mm_vector(strip_quotes(cfg["Inequality u-bounds"].as<std::string>()));
    } else {
        C.resize(0, H.cols());
        d.resize(0);
    }
}

// ---------------------------------------------------------------------------
// KKT residual analysis
// ---------------------------------------------------------------------------

std::map<std::string, double> kkt_conditions(
    const Eigen::VectorXd&             primal,
    const Eigen::VectorXd&             dual_eq,
    const Eigen::VectorXd&             dual_ineq,
    const Eigen::SparseMatrix<double>& H,
    const Eigen::VectorXd&             q,
    const Eigen::SparseMatrix<double>& A,
    const Eigen::VectorXd&             b,
    const Eigen::SparseMatrix<double>& C,
    const Eigen::VectorXd&             d,
    double norm_type)
{
    auto compute_norm = [&](const Eigen::VectorXd& v) -> double {
        if (norm_type == 1.0)
            return v.lpNorm<1>();
        if (norm_type == 2.0)
            return v.norm();
        if (norm_type == std::numeric_limits<double>::infinity())
            return v.lpNorm<Eigen::Infinity>();
        throw std::invalid_argument("Unsupported norm type");
    };

    const Eigen::VectorXd stationarity =
        H * primal + A.transpose() * dual_eq + C.transpose() * dual_ineq + q;

    const Eigen::VectorXd eq_residual   = A * primal - b;
    const Eigen::VectorXd ineq_residual = C * primal - d;
    const Eigen::VectorXd ineq_viol =
        ineq_residual.cwiseMax(Eigen::VectorXd::Zero(ineq_residual.size()));

    Eigen::VectorXd primal_res(eq_residual.size() + ineq_viol.size());
    primal_res << eq_residual, ineq_viol;

    const double complementarity =
        compute_norm((Eigen::VectorXd)(ineq_residual.array() * dual_ineq.array()));

    const double non_negativity = (C.rows() > 0)
        ? compute_norm(dual_ineq.cwiseMin(Eigen::VectorXd::Zero(dual_ineq.size())))
        : 0.0;

    return {
        {"stationarity",       compute_norm(stationarity)},
        {"primal_feasibility", compute_norm(primal_res)},
        {"complementarity",    complementarity},
        {"non_negativity",     non_negativity},
    };
}
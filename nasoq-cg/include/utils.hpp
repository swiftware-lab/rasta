#pragma once

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <map>
#include <limits>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Matrix utilities
// ---------------------------------------------------------------------------

template <typename T>
int countNonZeros(const T& matrix) {
    int count = 0;
    for (int k = 0; k < matrix.outerSize(); ++k)
        for (typename T::InnerIterator it(matrix, k); it; ++it)
            ++count;
    return count;
}

// Drops off-diagonal entries below `threshold` in absolute value.
// If `force_diagonal` is true, inserts a 1.0 on any missing diagonal entry.
// Input must be a concrete SparseMatrix, not a proxy/expression.
template <typename T>
Eigen::SparseMatrix<double> removeBelowThreshold(
    const T& matrix, double threshold, bool force_diagonal = false)
{
    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(matrix.nonZeros() + (force_diagonal ? matrix.rows() : 0));
    std::vector<bool> has_diag(matrix.rows(), false);

    for (int k = 0; k < matrix.outerSize(); ++k) {
        for (typename T::InnerIterator it(matrix, k); it; ++it) {
            if (it.row() == it.col()) {
                triplets.emplace_back(it.row(), it.col(), it.value());
                has_diag[it.row()] = true;
            } else if (std::abs(it.value()) >= threshold) {
                triplets.emplace_back(it.row(), it.col(), it.value());
            }
        }
    }

    if (force_diagonal) {
        for (int i = 0; i < matrix.rows(); ++i)
            if (!has_diag[i])
                triplets.emplace_back(i, i, 1.0);
    }

    Eigen::SparseMatrix<double> result(matrix.rows(), matrix.cols());
    result.setFromTriplets(triplets.begin(), triplets.end());
    result.makeCompressed();
    return result;
}

// ---------------------------------------------------------------------------
// MatrixMarket I/O
// ---------------------------------------------------------------------------

Eigen::SparseMatrix<double> parse_mm_sparse(const std::string& mm);
Eigen::VectorXd             parse_mm_vector(const std::string& mm);

void load_qp_problem(const std::string&           file_name,
                     Eigen::SparseMatrix<double>& H,
                     Eigen::VectorXd&             q,
                     Eigen::SparseMatrix<double>& A,
                     Eigen::VectorXd&             b,
                     Eigen::SparseMatrix<double>& C,
                     Eigen::VectorXd&             d);

// ---------------------------------------------------------------------------
// Post-solve analysis
// ---------------------------------------------------------------------------

// Returns a map with keys: stationarity, primal_feasibility, complementarity,
// non_negativity. `norm_type` accepts 1.0, 2.0, or Inf (default).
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
    double norm_type = std::numeric_limits<double>::infinity());
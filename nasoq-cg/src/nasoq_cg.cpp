#include "nasoq_cg.hpp"
#include "utils.hpp"

#include <chrono>
#include <iostream>
#include <stdexcept>

// ---------------------------------------------------------------------------
// Nasoq
// ---------------------------------------------------------------------------

Nasoq::Nasoq(const Eigen::SparseMatrix<double>& H, 
              const Eigen::VectorXd& q,
              const Eigen::SparseMatrix<double>& A, const Eigen::VectorXd& b,
              const Eigen::SparseMatrix<double>& C, const Eigen::VectorXd& d,
              const NasoqConfig& config)
    : config(config), H(H), A(A), C(C), q(q), b(b), d(d) 
{
    std::cout << "H: " << H.rows() << "x" << H.cols() << "  nnz=" << countNonZeros(H) << "\n"
              << "A: " << A.rows() << "x" << A.cols() << "  nnz=" << countNonZeros(A) << "\n"
              << "C: " << C.rows() << "x" << C.cols() << "  nnz=" << countNonZeros(C) << "\n";

    primal.resize(H.rows());
    dual_eq.resize(A.rows());
    dual_ineq.resize(C.rows());

    stats["Solver Name"]    = std::string("Nasoq");
    stats["Max Iterations"] = config.max_iter;
    stats["Tolerance"]      = config.tol;

    H_chol.compute(H);
    if (H_chol.info() != Eigen::Success)
        throw std::runtime_error("Cholesky factorization of H failed — H may not be SPD.");
    H_factorized = true;
}

Eigen::SparseMatrix<double, Eigen::RowMajor> Nasoq::constructKKT() const {
    const int n      = H.rows();
    const int m_eq   = A.rows();
    const int m_ineq = C.rows();
    const int total  = n + m_eq + m_ineq;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(countNonZeros(H) + 2 * countNonZeros(A) + 2 * countNonZeros(C) + m_ineq);

    for (int k = 0; k < H.outerSize(); ++k)
        for (decltype(H)::InnerIterator it(H, k); it; ++it)
            triplets.emplace_back(it.row(), it.col(), it.value());

    for (int k = 0; k < A.outerSize(); ++k) {
        for (decltype(A)::InnerIterator it(A, k); it; ++it) {
            triplets.emplace_back(n + it.row(), it.col(),     it.value());
            triplets.emplace_back(it.col(),     n + it.row(), it.value());
        }
    }

    for (int k = 0; k < C.outerSize(); ++k) {
        for (decltype(C)::InnerIterator it(C, k); it; ++it) {
            triplets.emplace_back(n + m_eq + it.row(), it.col(),            it.value());
            triplets.emplace_back(it.col(),            n + m_eq + it.row(), it.value());
        }
    }

    // Slack term on inequality dual block
    for (int i = 0; i < m_ineq; ++i)
        triplets.emplace_back(n + m_eq + i, n + m_eq + i, -1.0);

    Eigen::SparseMatrix<double, Eigen::RowMajor> KKT(total, total);
    KKT.setFromTriplets(triplets.begin(), triplets.end());
    KKT.makeCompressed();
    return KKT;
}

Eigen::VectorXd Nasoq::constructRHS() const {
    const int n      = H.rows();
    const int m_eq   = A.rows();
    const int m_ineq = C.rows();

    Eigen::VectorXd rhs(n + m_eq + m_ineq);
    rhs.head(n)          = -q;
    rhs.segment(n, m_eq) = b;
    rhs.tail(m_ineq)     = -d;
    return rhs;
}

Eigen::SparseMatrix<double, Eigen::ColMajor> Nasoq::constructSchurMatrix() const {
    const int n       = H.rows();
    const int m_eq    = A.rows();
    const int m_ineq  = C.rows();
    const int m_total = m_eq + m_ineq;

    // Build J = [A; C]
    std::vector<Eigen::Triplet<double>> j_triplets;
    j_triplets.reserve(countNonZeros(A) + countNonZeros(C));

    for (int k = 0; k < A.outerSize(); ++k)
        for (decltype(A)::InnerIterator it(A, k); it; ++it)
            j_triplets.emplace_back(it.row(), it.col(), it.value());

    for (int k = 0; k < C.outerSize(); ++k)
        for (decltype(C)::InnerIterator it(C, k); it; ++it)
            j_triplets.emplace_back(m_eq + it.row(), it.col(), it.value());

    Eigen::SparseMatrix<double> J(m_total, n);
    J.setFromTriplets(j_triplets.begin(), j_triplets.end());
    J.makeCompressed();

    // Solve H X = Jᵀ sparsely to avoid dense OOM on large problems
    Eigen::SparseMatrix<double> JT = J.transpose();
    JT.makeCompressed();

    Eigen::SparseMatrix<double> X = H_chol.solve(JT);
    if (H_chol.info() != Eigen::Success)
        throw std::runtime_error("H_chol.solve failed in constructSchurMatrix.");

    // S = J H⁻¹ Jᵀ
    Eigen::SparseMatrix<double> S = J * X;
    S.makeCompressed();

    // D: small perturbation on equality block, slack + perturbation on inequality block
    std::vector<Eigen::Triplet<double>> d_triplets;
    d_triplets.reserve(m_total);
    for (int i = 0; i < m_eq; ++i)
        d_triplets.emplace_back(i, i, config.diag_perturb);
    for (int i = 0; i < m_ineq; ++i)
        d_triplets.emplace_back(m_eq + i, m_eq + i, 1.0 + config.diag_perturb);

    Eigen::SparseMatrix<double> D(m_total, m_total);
    D.setFromTriplets(d_triplets.begin(), d_triplets.end());
    D.makeCompressed();

    Eigen::SparseMatrix<double, Eigen::ColMajor> S_final(m_total, m_total);
    S_final = S + D;
    S_final.prune(0.0);
    S_final.makeCompressed();

    std::cout << "Schur matrix nnz: " << countNonZeros(S_final) << "\n";
    return S_final;
}

Eigen::VectorXd Nasoq::constructSchurRHS() const {
    const int n       = H.rows();
    const int m_eq    = A.rows();
    const int m_ineq  = C.rows();
    const int m_total = m_eq + m_ineq;

    std::vector<Eigen::Triplet<double>> j_triplets;
    j_triplets.reserve(countNonZeros(A) + countNonZeros(C));

    for (int k = 0; k < A.outerSize(); ++k)
        for (decltype(A)::InnerIterator it(A, k); it; ++it)
            j_triplets.emplace_back(it.row(), it.col(), it.value());

    for (int k = 0; k < C.outerSize(); ++k)
        for (decltype(C)::InnerIterator it(C, k); it; ++it)
            j_triplets.emplace_back(m_eq + it.row(), it.col(), it.value());

    Eigen::SparseMatrix<double> J(m_total, n);
    J.setFromTriplets(j_triplets.begin(), j_triplets.end());
    J.makeCompressed();

    Eigen::VectorXd r_eq(m_total);
    r_eq.head(m_eq)   = b;
    r_eq.tail(m_ineq) = -d;

    Eigen::VectorXd H_inv_q = H_chol.solve(q);
    if (H_chol.info() != Eigen::Success)
        throw std::runtime_error("H_chol.solve failed in constructSchurRHS.");

    // RHS: -(J H⁻¹ q + r_eq)
    return -(J * H_inv_q) - r_eq;
}

void Nasoq::solve() {
    const Eigen::SparseMatrix<double, Eigen::ColMajor> S = constructSchurMatrix();
    const Eigen::VectorXd r = constructSchurRHS();

    const Eigen::VectorXd delta_lambda = get_descent(S, r);

    const int m_eq   = A.rows();
    const int m_ineq = C.rows();
    dual_eq   = delta_lambda.head(m_eq);
    dual_ineq = delta_lambda.tail(m_ineq);

    // Recover primal: x = H⁻¹(-q - Aᵀλ_eq - Cᵀλ_ineq)
    const Eigen::VectorXd rhs =
        -q - A.transpose() * dual_eq - C.transpose() * dual_ineq;

    primal = H_chol.solve(rhs);
    if (H_chol.info() != Eigen::Success)
        throw std::runtime_error("H_chol.solve failed in primal recovery.");
}

const Eigen::VectorXd& Nasoq::get_primal()    const { return primal; }
const Eigen::VectorXd& Nasoq::get_dual_eq()   const { return dual_eq; }
const Eigen::VectorXd& Nasoq::get_dual_ineq() const { return dual_ineq; }
const std::map<std::string, Nasoq::StatValue>& Nasoq::get_stats() const { return stats; }

// ---------------------------------------------------------------------------
// NasoqCG
// ---------------------------------------------------------------------------

NasoqCG::NasoqCG(const Eigen::SparseMatrix<double>& H,
                 const Eigen::VectorXd&             q,
                 const Eigen::SparseMatrix<double>& A,
                 const Eigen::VectorXd&             b,
                 const Eigen::SparseMatrix<double>& C,
                 const Eigen::VectorXd&             d,
                 const NasoqConfig&                 config)
    : Nasoq(H, q, A, b, C, d, config)
{
    stats["Solver Name"]              = std::string("Nasoq-CG");
    stats["Linear Solver Time (sec)"] = 0.0;
    stats["Memory Usage (bytes)"]     = 0.0;
}

Eigen::VectorXd NasoqCG::get_descent(const Eigen::SparseMatrix<double>& S,
                                      const Eigen::VectorXd&             rhs)
{
    const auto total_start = std::chrono::high_resolution_clock::now();

    // --- Preconditioner telemetry: measure ILUT NNZ for memory tracking ---
    const auto prec_start = std::chrono::high_resolution_clock::now();

    Eigen::SparseMatrix<double, Eigen::RowMajor> S_row = S;
    S_row.makeCompressed();

    InspectedILUT<double, int> lu;
    lu.setFillfactor(this->config.fill_factor);
    lu.compute(S_row);
    if (lu.info() != Eigen::Success)
        throw std::runtime_error("ILUT telemetry factorization failed.");

    const double memory_bytes = static_cast<double>(lu.luNonZeros()) * sizeof(double);

    stats["Preconditioner Time (sec)"] =
        std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - prec_start).count();

    // --- CG solve with IncompleteCholesky preconditioner ---
    using ICChol   = Eigen::IncompleteCholesky<double>;
    using CGSolver = Eigen::ConjugateGradient<Eigen::SparseMatrix<double>,
                                              Eigen::Lower | Eigen::Upper,
                                              ICChol>;
    CGSolver cg;
    cg.setMaxIterations(this->config.linear_solve_max_iter);
    cg.setTolerance(this->config.tol);
    cg.compute(S);

    if (cg.info() != Eigen::Success)
        std::cerr << "Warning: IncompleteCholesky factorization failed before solve.\n";

    const Eigen::VectorXd x = cg.solve(rhs);

    if (cg.info() != Eigen::Success) {
        std::cerr << "Warning: CG did not converge after " << cg.iterations()
                  << " iterations. Residual: " << cg.error() << "\n";
        stats["Linear Convergence"] = std::string("Failed");
    } else {
        stats["Linear Convergence"] = std::string("Success");
    }

    stats["Iterations"] = static_cast<int>(cg.iterations());

    const double elapsed =
        std::chrono::duration<double>(
            std::chrono::high_resolution_clock::now() - total_start).count();

    if (auto* p = std::get_if<double>(&stats["Linear Solver Time (sec)"]))
        *p += elapsed;
    else
        stats["Linear Solver Time (sec)"] = elapsed;

    if (auto* p = std::get_if<double>(&stats["Memory Usage (bytes)"]))
        *p = std::max(*p, memory_bytes);
    else
        stats["Memory Usage (bytes)"] = memory_bytes;

    return x;
}
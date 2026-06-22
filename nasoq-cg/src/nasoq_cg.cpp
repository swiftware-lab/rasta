#include "nasoq_cg.hpp"
#include "utils.hpp"

#include <algorithm>
#include <chrono>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseLU>
#include <Eigen/SuperLUSupport>
#include <unsupported/Eigen/SparseExtra>

// CompleteLUPreconditioner
template <typename Scalar_, typename StorageIndex_ = int>
class CompleteLUPreconditioner
    : public Eigen::SparseSolverBase<CompleteLUPreconditioner<Scalar_, StorageIndex_>>
{
public:
    using Scalar       = Scalar_;
    using StorageIndex = StorageIndex_;
    using RealScalar   = typename Eigen::NumTraits<Scalar>::Real;
    using Vector       = Eigen::Matrix<Scalar, Eigen::Dynamic, 1>;
    using MatrixType   = Eigen::SparseMatrix<Scalar, Eigen::ColMajor, StorageIndex>;

    enum { ColsAtCompileTime = Eigen::Dynamic, MaxColsAtCompileTime = Eigen::Dynamic };

    CompleteLUPreconditioner() : m_info(Eigen::Success) {}

    template <typename MatType>
    explicit CompleteLUPreconditioner(const MatType& mat) : m_info(Eigen::Success)
    {
        compute(mat);
    }

    Eigen::Index rows() const { return m_lu.rows(); }
    Eigen::Index cols() const { return m_lu.cols(); }

    template <typename MatType>
    CompleteLUPreconditioner& compute(const MatType& mat)
    {
        MatrixType A = mat;          // implicit conversion to ColMajor if needed
        m_lu.compute(A);
        m_info = (m_lu.info() == Eigen::Success) ? Eigen::Success : Eigen::NumericalIssue;
        this->m_isInitialized = true;
        return *this;
    }

    template <typename Rhs, typename Dest>
    void _solve_impl(const Rhs& b, Dest& x) const { x = m_lu.solve(b); }

    Eigen::ComputationInfo info() const { return m_info; }

private:
    Eigen::SparseLU<MatrixType> m_lu;
    Eigen::ComputationInfo      m_info;
};

namespace {

std::string precondKindLabel(PreconditionerKind kind)
{
    switch (kind) {
        case PreconditionerKind::CompleteLU:    return "Nasoq-CG-LU";
        case PreconditionerKind::IncompleteILU: return "Nasoq-CG-ILU";
        case PreconditionerKind::SuperILU:      return "Nasoq-CG-SuperILU";
    }
    return "Nasoq-CG";
}

} 

// Nasoq base class

Nasoq::Nasoq(const Eigen::SparseMatrix<double>& H,
             const Eigen::VectorXd&             q,
             const Eigen::SparseMatrix<double>& A,
             const Eigen::VectorXd&             b,
             const Eigen::SparseMatrix<double>& C,
             const Eigen::VectorXd&             d,
             const NasoqConfig&                 config)
    : config(config), H(H), A(A), C(C), q(q), b(b), d(d)
{
    std::cout << "H: " << H.rows() << "x" << H.cols() << "  nnz=" << H.nonZeros() << "\n"
              << "A: " << A.rows() << "x" << A.cols() << "  nnz=" << A.nonZeros() << "\n"
              << "C: " << C.rows() << "x" << C.cols() << "  nnz=" << C.nonZeros() << "\n";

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

Eigen::SparseMatrix<double, Eigen::RowMajor> Nasoq::constructKKT() const
{
    const int n      = H.rows();
    const int m_eq   = A.rows();
    const int m_ineq = C.rows();
    const int total  = n + m_eq + m_ineq;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(H.nonZeros() + 2*A.nonZeros() + 2*C.nonZeros() + m_eq + m_ineq);

    // Primal block (H)
    for (int k = 0; k < H.outerSize(); ++k)
        for (decltype(H)::InnerIterator it(H, k); it; ++it)
            triplets.emplace_back(it.row(), it.col(), it.value());

    for (int k = 0; k < A.outerSize(); ++k)
        for (decltype(A)::InnerIterator it(A, k); it; ++it) {
            triplets.emplace_back(n + it.row(), it.col(),     it.value());
            triplets.emplace_back(it.col(),     n + it.row(), it.value());
        }

    for (int k = 0; k < C.outerSize(); ++k)
        for (decltype(C)::InnerIterator it(C, k); it; ++it) {
            triplets.emplace_back(n + m_eq + it.row(), it.col(),            it.value());
            triplets.emplace_back(it.col(),            n + m_eq + it.row(), it.value());
        }

    for (int i = 0; i < m_eq;   ++i)
        triplets.emplace_back(n + i,        n + i,        -config.diag_perturb);
    for (int i = 0; i < m_ineq; ++i)
        triplets.emplace_back(n + m_eq + i, n + m_eq + i, -(1.0 + config.diag_perturb));

    Eigen::SparseMatrix<double, Eigen::RowMajor> KKT(total, total);
    KKT.setFromTriplets(triplets.begin(), triplets.end());
    KKT.makeCompressed();
    return KKT;
}

Eigen::VectorXd Nasoq::constructRHS() const
{
    const int n      = H.rows();
    const int m_eq   = A.rows();
    const int m_ineq = C.rows();

    Eigen::VectorXd rhs(n + m_eq + m_ineq);
    rhs.head(n)          = -q;
    rhs.segment(n, m_eq) =  b;
    rhs.tail(m_ineq)     = -d;
    return rhs;
}

Eigen::SparseMatrix<double, Eigen::ColMajor> Nasoq::constructSchurMatrix() const
{
    const int n       = H.rows();
    const int m_eq    = A.rows();
    const int m_ineq  = C.rows();
    const int m_total = m_eq + m_ineq;

    std::vector<Eigen::Triplet<double>> j_triplets;
    j_triplets.reserve(A.nonZeros() + C.nonZeros());

    for (int k = 0; k < A.outerSize(); ++k)
        for (decltype(A)::InnerIterator it(A, k); it; ++it)
            j_triplets.emplace_back(it.row(), it.col(), it.value());

    for (int k = 0; k < C.outerSize(); ++k)
        for (decltype(C)::InnerIterator it(C, k); it; ++it)
            j_triplets.emplace_back(m_eq + it.row(), it.col(), it.value());

    Eigen::SparseMatrix<double> J(m_total, n);
    J.setFromTriplets(j_triplets.begin(), j_triplets.end());
    J.makeCompressed();

    Eigen::SparseMatrix<double> JT = J.transpose();
    JT.makeCompressed();

    Eigen::SparseMatrix<double> X = H_chol.solve(JT);
    if (H_chol.info() != Eigen::Success)
        throw std::runtime_error("H_chol.solve failed in constructSchurMatrix.");

    Eigen::SparseMatrix<double, Eigen::ColMajor> S = J * X;
    S.makeCompressed();

    std::vector<Eigen::Triplet<double>> d_triplets;
    d_triplets.reserve(m_total);
    for (int i = 0; i < m_eq;   ++i)
        d_triplets.emplace_back(i,        i,        config.diag_perturb);
    for (int i = 0; i < m_ineq; ++i)
        d_triplets.emplace_back(m_eq + i, m_eq + i, 1.0 + config.diag_perturb);

    Eigen::SparseMatrix<double> D(m_total, m_total);
    D.setFromTriplets(d_triplets.begin(), d_triplets.end());
    D.makeCompressed();

    S = S + D;
    S.prune(0.0);
    S.makeCompressed();

    std::cout << "Schur matrix nnz: " << S.nonZeros() << "\n";
    return S;
}

Eigen::VectorXd Nasoq::constructSchurRHS() const
{
    const int n       = H.rows();
    const int m_eq    = A.rows();
    const int m_ineq  = C.rows();
    const int m_total = m_eq + m_ineq;

    std::vector<Eigen::Triplet<double>> j_triplets;
    j_triplets.reserve(A.nonZeros() + C.nonZeros());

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
    r_eq.head(m_eq)   =  b;
    r_eq.tail(m_ineq) = -d;

    Eigen::VectorXd H_inv_q = H_chol.solve(q);
    if (H_chol.info() != Eigen::Success)
        throw std::runtime_error("H_chol.solve failed in constructSchurRHS.");

    return -(J * H_inv_q) - r_eq;
}

void Nasoq::solve()
{
    const Eigen::SparseMatrix<double, Eigen::ColMajor> S = constructSchurMatrix();
    const Eigen::VectorXd r = constructSchurRHS();
    const Eigen::VectorXd delta_lambda = get_descent(S, r);

    const int m_eq   = A.rows();
    const int m_ineq = C.rows();
    dual_eq   = delta_lambda.head(m_eq);
    dual_ineq = delta_lambda.tail(m_ineq);

    primal = H_chol.solve(-q - A.transpose() * dual_eq - C.transpose() * dual_ineq);
    if (H_chol.info() != Eigen::Success)
        throw std::runtime_error("H_chol.solve failed in primal recovery.");
}

const Eigen::VectorXd&                  Nasoq::get_primal()    const { return primal; }
const Eigen::VectorXd&                  Nasoq::get_dual_eq()   const { return dual_eq; }
const Eigen::VectorXd&                  Nasoq::get_dual_ineq() const { return dual_ineq; }
const std::map<std::string, Nasoq::StatValue>& Nasoq::get_stats() const { return stats; }

// NasoqCG

NasoqCG::NasoqCG(const Eigen::SparseMatrix<double>& H,
                 const Eigen::VectorXd&             q,
                 const Eigen::SparseMatrix<double>& A,
                 const Eigen::VectorXd&             b,
                 const Eigen::SparseMatrix<double>& C,
                 const Eigen::VectorXd&             d,
                 const NasoqConfig&                 config)
    : Nasoq(H, q, A, b, C, d, config)
{
    stats["Solver Name"]              = precondKindLabel(config.precond_kind);
    stats["Linear Solver Time (sec)"] = 0.0;
    stats["Memory Usage (bytes)"]     = 0.0;
}

void NasoqCG::solve()
{
    const Eigen::SparseMatrix<double, Eigen::RowMajor> KKT = constructKKT();
    const Eigen::VectorXd rhs = constructRHS();
    const Eigen::VectorXd x   = get_descent(KKT, rhs);

    const int n      = H.rows();
    const int m_eq   = A.rows();
    const int m_ineq = C.rows();
    primal    = x.head(n);
    dual_eq   = x.segment(n, m_eq);
    dual_ineq = x.tail(m_ineq);
}

Eigen::VectorXd NasoqCG::get_descent(const Eigen::SparseMatrix<double>& KKT,
                                       const Eigen::VectorXd&             rhs)
{
    switch (config.precond_kind) {
        case PreconditionerKind::CompleteLU:    return get_descent_complete_lu(KKT, rhs);
        case PreconditionerKind::IncompleteILU: return get_descent_incomplete_ilu(KKT, rhs);
        case PreconditionerKind::SuperILU:
        default:                                return get_descent_super_ilu(KKT, rhs);
    }
}

void NasoqCG::export_step_matrices(const Eigen::SparseMatrix<double>& KKT,
                                    const Eigen::VectorXd&             rhs) const
{
    const std::string base = "../../logs/mtx/";
    const std::string tag  = std::to_string(step_counter);
    Eigen::saveMarket(KKT, base + "KKT_matrix_step_" + tag + ".mtx");
    Eigen::saveMarketVector(rhs, base + "rhs_vector_step_" + tag + ".mtx");
}

// Complete LU 

Eigen::VectorXd NasoqCG::get_descent_complete_lu(const Eigen::SparseMatrix<double>& KKT,
                                                   const Eigen::VectorXd&             rhs)
{
    const auto t0 = std::chrono::high_resolution_clock::now();
    export_step_matrices(KKT, rhs);

    using SolverType = Eigen::ConjugateGradient<Eigen::SparseMatrix<double>,
                                                 Eigen::Lower | Eigen::Upper,
                                                 CompleteLUPreconditioner<double>>;
    SolverType solver;
    solver.setMaxIterations(config.linear_solve_max_iter);
    solver.setTolerance(config.tol);
    solver.compute(KKT);

    // Exact factorisation: no post-apply pruning needed (pass threshold = 0).
    return run_pcg(KKT, rhs, solver, t0, static_cast<double>(KKT.nonZeros()), 0.0);
}

// Incomplete LU solver 

Eigen::VectorXd NasoqCG::get_descent_incomplete_ilu(const Eigen::SparseMatrix<double>& KKT,
                                                      const Eigen::VectorXd&             rhs)
{
    const auto t0 = std::chrono::high_resolution_clock::now();
    export_step_matrices(KKT, rhs);

    using SolverType = Eigen::ConjugateGradient<Eigen::SparseMatrix<double>,
                                                 Eigen::Lower | Eigen::Upper,
                                                 Eigen::IncompleteLUT<double>>;
    SolverType solver;
    solver.preconditioner().setDroptol(0.0);
    solver.preconditioner().setFillfactor(static_cast<int>(config.fill_factor));
    solver.setMaxIterations(config.linear_solve_max_iter);
    solver.setTolerance(config.tol);
    solver.compute(KKT);

    const double precond_nnz = config.fill_factor * static_cast<double>(KKT.nonZeros());
    return run_pcg(KKT, rhs, solver, t0, precond_nnz, config.sparsification_threshold);
}

// Super ILU 
Eigen::VectorXd NasoqCG::get_descent_super_ilu(const Eigen::SparseMatrix<double>& KKT,
                                                 const Eigen::VectorXd&             rhs)
{
    const auto t0 = std::chrono::high_resolution_clock::now();
    export_step_matrices(KKT, rhs);

    using SolverType = Eigen::ConjugateGradient<Eigen::SparseMatrix<double>,
                                                 Eigen::Lower | Eigen::Upper,
                                                 Eigen::SuperILU<Eigen::SparseMatrix<double>>>;
    SolverType solver;
    solver.preconditioner().options().ColPerm        = MMD_AT_PLUS_A;
    solver.preconditioner().options().RowPerm        = LargeDiag_AWPM;
    solver.preconditioner().options().ILU_DropTol    = config.sparsification_threshold;
    solver.preconditioner().options().ILU_FillFactor = config.fill_factor;
    solver.setMaxIterations(config.linear_solve_max_iter);
    solver.setTolerance(config.tol);
    solver.compute(KKT);

    const double precond_nnz = config.fill_factor * static_cast<double>(KKT.nonZeros());
    return run_pcg(KKT, rhs, solver, t0, precond_nnz, 0.0);
}


//Preconditioner wrapper

template <typename PreconditionerT>
Eigen::VectorXd NasoqCG::run_pcg(
    const Eigen::SparseMatrix<double>& KKT,
    const Eigen::VectorXd&             rhs,
    Eigen::ConjugateGradient<Eigen::SparseMatrix<double>,
                              Eigen::Lower | Eigen::Upper,
                              PreconditionerT>& solver,
    const std::chrono::high_resolution_clock::time_point& t0,
    double precond_nnz,
    double sparsification_threshold)
{
    const double eps = std::numeric_limits<double>::epsilon();

    int         iterations     = 0;
    std::string converge_status = "Failed";
    Eigen::VectorXd x = Eigen::VectorXd::Zero(KKT.rows());
    Eigen::VectorXd r = rhs;

    if (solver.info() != Eigen::Success) {
        std::cerr << "Warning: CG preconditioner factorization failed.\n";
    } else {
        std::cout << "\n--- STARTING C++ CG TRACKING ---\n";

        std::ios_base::fmtflags saved_flags(std::cout.flags());
        std::cout << std::scientific << std::setprecision(6);

        // Preconditioner apply with optional post-solve pruning.
        auto apply_precond = [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            Eigen::VectorXd z = solver.preconditioner().solve(v);
            if (sparsification_threshold > 0.0)
                z = z.unaryExpr([sparsification_threshold](double val) {
                    return std::abs(val) < sparsification_threshold ? 0.0 : val;
                });
            return z;
        };

        Eigen::VectorXd z = apply_precond(r);
        Eigen::VectorXd p = z;
        double rsold = r.dot(z);

        if (rsold < 0.0)
            std::cout << "[C++] WARNING: initial r·z = " << rsold << " < 0.\n";

        const double threshold = config.tol * rhs.norm();

        for (iterations = 0; iterations < config.linear_solve_max_iter; ++iterations) {
            std::cout << "[C++] Iter " << iterations
                      << ": x_norm = "   << x.norm()
                      << ", res_norm = " << r.norm() << "\n";

            const Eigen::VectorXd Ap  = KKT * p;
            const double          pAp = p.dot(Ap);

            if (std::abs(pAp) < eps) {
                std::cout << "[C++] Breakdown: |pAp| < eps.\n";
                break;
            }
            if (pAp < 0.0)
                std::cout << "[C++] WARNING: pAp = " << pAp << " < 0 (indefinite).\n";

            const double alpha = rsold / pAp;
            x = x + alpha * p;
            r = r - alpha * Ap;

            if (r.norm() < threshold) {
                converge_status = "Success";
                break;
            }

            z = apply_precond(r);
            const double rsnew = r.dot(z);

            if (std::abs(rsnew) < eps) {
                std::cout << "[C++] Breakdown: |rsnew| < eps.\n";
                break;
            }
            if (rsnew < 0.0)
                std::cout << "[C++] WARNING: rsnew = " << rsnew << " < 0.\n";

            p     = z + (rsnew / rsold) * p;
            rsold = rsnew;
        }

        std::cout.flags(saved_flags);
        std::cout << "--------------------------------\n\n";
    }

    // Stats bookkeeping
    const double elapsed = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - t0).count();

    stats["Linear Convergence"] = converge_status;
    stats["Iterations"]         = iterations;

    if (auto* p = std::get_if<double>(&stats["Linear Solver Time (sec)"]))
        *p += elapsed;
    else
        stats["Linear Solver Time (sec)"] = elapsed;

    const double mem = precond_nnz * sizeof(double);
    if (auto* p = std::get_if<double>(&stats["Memory Usage (bytes)"]))
        *p = std::max(*p, mem);
    else
        stats["Memory Usage (bytes)"] = mem;

    ++step_counter;
    return x;
}
#include "nasoq_cg.hpp"
#include "utils.hpp"
#ifdef USE_CUDA
#include "spmv_cuda.hpp"
#endif

#include <chrono>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <algorithm>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/SparseLU>
#include <Eigen/SuperLUSupport>

template <typename Scalar_, typename StorageIndex_ = int>
class CompleteLUPreconditioner
    : public Eigen::SparseSolverBase<CompleteLUPreconditioner<Scalar_, StorageIndex_>> {
public:
    typedef Scalar_ Scalar;
    typedef StorageIndex_ StorageIndex;
    typedef typename Eigen::NumTraits<Scalar>::Real RealScalar;
    typedef Eigen::Matrix<Scalar, Eigen::Dynamic, 1> Vector;
    typedef Eigen::SparseMatrix<Scalar, Eigen::ColMajor, StorageIndex> MatrixType;
    enum { ColsAtCompileTime = Eigen::Dynamic, MaxColsAtCompileTime = Eigen::Dynamic };

    CompleteLUPreconditioner() : m_info(Eigen::Success) {}

    template <typename MatType>
    explicit CompleteLUPreconditioner(const MatType& mat) : m_info(Eigen::Success) {
        compute(mat);
    }

    Eigen::Index rows() const { return m_lu.rows(); }
    Eigen::Index cols() const { return m_lu.cols(); }

    template <typename MatType>
    CompleteLUPreconditioner& compute(const MatType& mat) {
        MatrixType A = mat;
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
    Eigen::ComputationInfo m_info;
};

namespace {
std::string precondKindLabel(PreconditionerKind kind) {
    switch (kind) {
        case PreconditionerKind::CompleteLU:    return "Nasoq-CG-LU";
        case PreconditionerKind::IncompleteILU: return "Nasoq-CG-ILU";
        case PreconditionerKind::SuperILU:      return "Nasoq-CG-SuperILU";
    }
    return "Nasoq-CG";
}
} 


Nasoq::Nasoq(const Eigen::SparseMatrix<double>& H,
             const Eigen::VectorXd& q,
             const Eigen::SparseMatrix<double>& A, const Eigen::VectorXd& b,
             const Eigen::SparseMatrix<double>& C, const Eigen::VectorXd& d,
             const NasoqConfig& config)
    : config(config), H(H), A(A), C(C), q(q), b(b), d(d)
{
    primal.resize(H.rows());
    dual_eq.resize(A.rows());
    dual_ineq.resize(C.rows());

    stats["Solver Name"]    = std::string("Nasoq");
    stats["Max Iterations"] = config.max_iter;
    stats["Tolerance"]      = config.tol;
}
Nasoq::~Nasoq() = default;

Eigen::SparseMatrix<double, Eigen::RowMajor> Nasoq::constructKKT() const {
    const int n      = H.rows();
    const int m_eq   = A.rows();
    const int m_ineq = C.rows();
    const int total  = n + m_eq + m_ineq;

    std::vector<Eigen::Triplet<double>> triplets;
    triplets.reserve(H.nonZeros() + 2*A.nonZeros() + 2*C.nonZeros() + m_eq + m_ineq);

    for (int k = 0; k < H.outerSize(); ++k)
        for (decltype(H)::InnerIterator it(H,k); it; ++it)
            triplets.emplace_back(it.row(), it.col(), it.value());

    for (int k = 0; k < A.outerSize(); ++k)
        for (decltype(A)::InnerIterator it(A,k); it; ++it) {
            triplets.emplace_back(n + it.row(), it.col(),     it.value());
            triplets.emplace_back(it.col(),     n + it.row(), it.value());
        }

    for (int k = 0; k < C.outerSize(); ++k)
        for (decltype(C)::InnerIterator it(C,k); it; ++it) {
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

const Eigen::VectorXd& Nasoq::get_primal()    const { return primal; }
const Eigen::VectorXd& Nasoq::get_dual_eq()   const { return dual_eq; }
const Eigen::VectorXd& Nasoq::get_dual_ineq() const { return dual_ineq; }
const std::map<std::string, Nasoq::StatValue>& Nasoq::get_stats() const { return stats; }

NasoqCG::NasoqCG(const Eigen::SparseMatrix<double>& H,
                 const Eigen::VectorXd&             q,
                 const Eigen::SparseMatrix<double>& A,
                 const Eigen::VectorXd&             b,
                 const Eigen::SparseMatrix<double>& C,
                 const Eigen::VectorXd&             d,
                 const NasoqConfig&                 config)
    : Nasoq(H, q, A, b, C, d, config)
{
    std::string label = precondKindLabel(config.precond_kind);
    if (config.spmv_backend == SpMVBackend::CudaGPU) label += "-GPUSpMV";
    stats["Solver Name"] = label;
    stats["Linear Solver Time (sec)"] = 0.0;
    stats["Memory Usage (bytes)"]     = 0.0;
}

void NasoqCG::solve() {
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

Eigen::VectorXd NasoqCG::solve_system(const Eigen::SparseMatrix<double>& KKT,
                                        const Eigen::VectorXd&             rhs)
{
    return get_descent(KKT, rhs);
}

Eigen::VectorXd NasoqCG::get_descent(const Eigen::SparseMatrix<double>& KKT,
                                       const Eigen::VectorXd& rhs) {
    switch (config.precond_kind) {
        case PreconditionerKind::CompleteLU:    return get_descent_complete_lu(KKT, rhs);
        case PreconditionerKind::IncompleteILU: return get_descent_incomplete_ilu(KKT, rhs);
        case PreconditionerKind::SuperILU:
        default:                                return get_descent_super_ilu(KKT, rhs);
    }
}

Eigen::VectorXd NasoqCG::get_descent_complete_lu(const Eigen::SparseMatrix<double>& KKT,
                                                   const Eigen::VectorXd& rhs) {
    const auto t0 = std::chrono::high_resolution_clock::now();

    using SolverType = Eigen::ConjugateGradient<Eigen::SparseMatrix<double>,
                                                 Eigen::Lower | Eigen::Upper,
                                                 CompleteLUPreconditioner<double>>;
    SolverType solver;
    solver.setMaxIterations(config.linear_solve_max_iter);
    solver.setTolerance(config.tol);
    solver.compute(KKT);

    return run_pcg(KKT, rhs, solver, t0, static_cast<double>(KKT.nonZeros()), 0.0);
}


Eigen::VectorXd NasoqCG::get_descent_incomplete_ilu(const Eigen::SparseMatrix<double>& KKT,
                                                      const Eigen::VectorXd& rhs) {
    const auto t0 = std::chrono::high_resolution_clock::now();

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


Eigen::VectorXd NasoqCG::get_descent_super_ilu(const Eigen::SparseMatrix<double>& KKT,
                                                 const Eigen::VectorXd& rhs) {
    const auto t0 = std::chrono::high_resolution_clock::now();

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


template <typename PreconditionerT>
Eigen::VectorXd NasoqCG::run_pcg(
    const Eigen::SparseMatrix<double>& KKT,
    const Eigen::VectorXd& rhs,
    Eigen::ConjugateGradient<Eigen::SparseMatrix<double>,
                              Eigen::Lower | Eigen::Upper,
                              PreconditionerT>& solver,
    const std::chrono::high_resolution_clock::time_point& t0,
    double precond_nnz,
    double sparsification_threshold)
{
    const double eps = std::numeric_limits<double>::epsilon();

    Eigen::ComputationInfo info = solver.info();
    int iterations = 0;
    std::string converge_status = "Failed";
    Eigen::VectorXd x = Eigen::VectorXd::Zero(KKT.rows());
    Eigen::VectorXd r = rhs;

    if (info == Eigen::Success) {
        // Apply preconditioner, then prune z if a threshold is set.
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

        const double threshold = config.tol * rhs.norm();
        #ifdef USE_CUDA
        std::unique_ptr<CudaCSRSpMV> gpu_spmv;
        if (config.spmv_backend == SpMVBackend::CudaGPU)
            gpu_spmv = std::make_unique<CudaCSRSpMV>(KKT);
        #endif  

        for (iterations = 0; iterations < config.linear_solve_max_iter; ++iterations) {

    Eigen::VectorXd Ap(KKT.rows());          // declare the vector the loop uses
#ifdef USE_CUDA
    if (gpu_spmv) gpu_spmv->multiply(p, Ap);
    else          Ap = KKT * p;
#else
    Ap = KKT * p;
#endif
// Temp check 
// #ifdef USE_CUDA
//     if (gpu_spmv) {
//         const Eigen::VectorXd Ap_cpu = KKT * p;
//         const double diff = (Ap - Ap_cpu).norm() / (Ap_cpu.norm() + 1e-30);
//         if (diff > 1e-10)
//             std::cerr << "SpMV MISMATCH at iter " << iterations
//                       << ": rel=" << diff << "\n";
//     }
// #endif

    const double pAp = p.dot(Ap);


            if (std::abs(pAp) < eps)   
                break;

            const double alpha = rsold / pAp;
            x = x + alpha * p;
            r = r - alpha * Ap;

            if (r.norm() < threshold) {
                converge_status = "Success";
                break;
            }

            z = apply_precond(r);
            const double rsnew = r.dot(z);

            if (std::abs(rsnew) < eps)
                break;

            p     = z + (rsnew / rsold) * p;
            rsold = rsnew;
        }
    } else {
        std::cerr << "Warning: CG preconditioner factorization failed.\n";
    }

    const double elapsed = std::chrono::duration<double>(
        std::chrono::high_resolution_clock::now() - t0).count();

    stats["Linear Convergence"] = converge_status;
    stats["Iterations"]         = iterations;

    if (auto* pt = std::get_if<double>(&stats["Linear Solver Time (sec)"]))
        *pt += elapsed;
    else
        stats["Linear Solver Time (sec)"] = elapsed;

    const double mem = precond_nnz * sizeof(double);
    if (auto* pm = std::get_if<double>(&stats["Memory Usage (bytes)"]))
        *pm = std::max(*pm, mem);
    else
        stats["Memory Usage (bytes)"] = mem;

    return x;
}
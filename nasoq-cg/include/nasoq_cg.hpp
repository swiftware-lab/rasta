#pragma once
#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <chrono>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

// ---------------------------------------------------------------------------
// PreconditionerKind
// ---------------------------------------------------------------------------

enum class PreconditionerKind {
    CompleteLU,     // Exact SparseLU — diagnostic baseline
    IncompleteILU,  // Eigen IncompleteLUT — mirrors Python's spilu
    SuperILU,       // SuperLU-backed ILU — closest C++ equivalent to spilu
};

// ---------------------------------------------------------------------------
// NasoqConfig
// ---------------------------------------------------------------------------

struct NasoqConfig {
    int max_iter = 1000;
    int linear_solve_max_iter = 1000;
    double tol = 1e-6;
    double sparsification_threshold = 0.0001;
    int fill_factor = 10;
    double diag_perturb = 1e-8;
    PreconditionerKind precond_kind = PreconditionerKind::SuperILU;
};

class Nasoq {
public:
    using StatValue = std::variant<int, double, std::string>;

    Nasoq(const Eigen::SparseMatrix<double>& H,
          const Eigen::VectorXd&             q,
          const Eigen::SparseMatrix<double>& A      = Eigen::SparseMatrix<double>(),
          const Eigen::VectorXd&             b      = Eigen::VectorXd(),
          const Eigen::SparseMatrix<double>& C      = Eigen::SparseMatrix<double>(),
          const Eigen::VectorXd&             d      = Eigen::VectorXd(),
          const NasoqConfig&                 config = {});

    virtual ~Nasoq() = default;
    virtual void solve();

    const Eigen::VectorXd&                  get_primal()    const;
    const Eigen::VectorXd&                  get_dual_eq()   const;
    const Eigen::VectorXd&                  get_dual_ineq() const;
    const std::map<std::string, StatValue>& get_stats()     const;

    Eigen::SparseMatrix<double, Eigen::RowMajor> constructKKT()         const;
    Eigen::VectorXd                              constructRHS()         const;
    Eigen::SparseMatrix<double, Eigen::ColMajor> constructSchurMatrix() const;
    Eigen::VectorXd                              constructSchurRHS()    const;

protected:
    virtual Eigen::VectorXd get_descent(const Eigen::SparseMatrix<double>& S,
                                         const Eigen::VectorXd&             rhs) = 0;

    NasoqConfig                      config;
    std::map<std::string, StatValue> stats;

    Eigen::SparseMatrix<double> H, A, C;
    Eigen::VectorXd             q, b, d;
    Eigen::VectorXd             primal, dual_eq, dual_ineq;

    Eigen::SimplicialLLT<Eigen::SparseMatrix<double>> H_chol;
    bool H_factorized = false;
};
class NasoqCG : public Nasoq {
public:
    explicit NasoqCG(
        const Eigen::SparseMatrix<double>& H,
        const Eigen::VectorXd&             q,
        const Eigen::SparseMatrix<double>& A      = Eigen::SparseMatrix<double>(),
        const Eigen::VectorXd&             b      = Eigen::VectorXd(),
        const Eigen::SparseMatrix<double>& C      = Eigen::SparseMatrix<double>(),
        const Eigen::VectorXd&             d      = Eigen::VectorXd(),
        const NasoqConfig&                 config = {});

    void solve() override;

protected:
    Eigen::VectorXd get_descent(const Eigen::SparseMatrix<double>& KKT,
                                 const Eigen::VectorXd&             rhs) override;

private:
    void export_step_matrices(const Eigen::SparseMatrix<double>& KKT,
                               const Eigen::VectorXd&             rhs) const;

    Eigen::VectorXd get_descent_complete_lu   (const Eigen::SparseMatrix<double>& KKT,
                                                const Eigen::VectorXd&             rhs);
    Eigen::VectorXd get_descent_incomplete_ilu(const Eigen::SparseMatrix<double>& KKT,
                                                const Eigen::VectorXd&             rhs);
    Eigen::VectorXd get_descent_super_ilu     (const Eigen::SparseMatrix<double>& KKT,
                                                const Eigen::VectorXd&             rhs);

    template <typename PreconditionerT>
    Eigen::VectorXd run_pcg(
        const Eigen::SparseMatrix<double>& KKT,
        const Eigen::VectorXd&             rhs,
        Eigen::ConjugateGradient<Eigen::SparseMatrix<double>,
                                  Eigen::Lower | Eigen::Upper,
                                  PreconditionerT>& solver,
        const std::chrono::high_resolution_clock::time_point& t0,
        double precond_nnz,
        double sparsification_threshold = 0.0);

    int step_counter = 0;
};
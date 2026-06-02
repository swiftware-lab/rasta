#pragma once

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/IterativeLinearSolvers>
#include <Eigen/Sparse>
#include <Eigen/SparseCholesky>
#include <Eigen/SparseLU>

#include <chrono>
#include <map>
#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

struct NasoqConfig {
    int    max_iter                 = 1000;
    double tol                      = 1e-6;
    bool   verbose                  = false;
    double diag_perturb             = 1e-8;
    int    fill_factor              = 10;
    double sparsification_threshold = 1e-2;
    int    linear_solve_max_iter    = 1000;
    int    gmres_restart            = 4;
};

// ---------------------------------------------------------------------------
// InspectedILUT — wrapper for NNZ values 
// ---------------------------------------------------------------------------

template <typename Scalar = double, typename StorageIndex = int>
class InspectedILUT : public Eigen::IncompleteLUT<Scalar, StorageIndex> {
public:
    using Base = Eigen::IncompleteLUT<Scalar, StorageIndex>;
    InspectedILUT() : Base() {}

    int luNonZeros() const { return this->m_lu.nonZeros(); }
};

// ---------------------------------------------------------------------------
// Nasoq — base QP solver (Schur complement formulation)
// ---------------------------------------------------------------------------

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

    ~Nasoq() = default;

    void solve();

    const Eigen::VectorXd&                  get_primal()    const;
    const Eigen::VectorXd&                  get_dual_eq()   const;
    const Eigen::VectorXd&                  get_dual_ineq() const;
    const std::map<std::string, StatValue>& get_stats()     const;

    // Exposed for testing / inspection
    Eigen::SparseMatrix<double, Eigen::RowMajor>  constructKKT()         const;
    Eigen::VectorXd                               constructRHS()         const;
    Eigen::SparseMatrix<double, Eigen::ColMajor>  constructSchurMatrix() const;
    Eigen::VectorXd                               constructSchurRHS()    const;

protected:
    // Subclasses implement the linear solve for the Schur system.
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

// ---------------------------------------------------------------------------
// NasoqCG — CG + IncompleteCholesky preconditioner
// ---------------------------------------------------------------------------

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

protected:
    Eigen::VectorXd get_descent(const Eigen::SparseMatrix<double>& S,
                                const Eigen::VectorXd&             rhs) override;
};
#pragma once
#include "nasoq_cg.hpp"
#include <tuple>
#include <vector>

struct OuterSolution {
    Eigen::VectorXd x, y, z;
    bool converged  = false;
    int  iterations = 0;
};

class NasoqOuterSolver {
public:
    NasoqOuterSolver(const Eigen::SparseMatrix<double>& H,
                     const Eigen::VectorXd&             q,
                     const Eigen::SparseMatrix<double>& A,
                     const Eigen::VectorXd&             b,
                     const Eigen::SparseMatrix<double>& C,
                     const Eigen::VectorXd&             d,
                     const NasoqConfig&                 config = {});

    OuterSolution solve();
    const std::map<std::string, Nasoq::StatValue>& get_stats() const;

private:
    Eigen::SparseMatrix<double>                  build_C_active()                          const;
    Eigen::VectorXd                              build_d_active()                           const;
    Eigen::VectorXd                              build_direction_rhs(int add_idx, int m_act) const;
    std::tuple<double, int, int>                 constraint_satisfaction()                  const;
    std::tuple<double, double, int>              step_size(const Eigen::VectorXd& alpha,
                                                           const Eigen::VectorXd& mu,
                                                           int add_idx)                     const;
    void update_dual_ineq_final();
    void drop_dual_row(int idx);
    void compute_and_store_kkt_stats(int num_violated);

    bool inner_direction_solve(int add_idx, Eigen::VectorXd& descent);
    void merge_inner_stats(const std::map<std::string, Nasoq::StatValue>& inner);
    OuterSolution build_solution() const;

    Eigen::SparseMatrix<double>                H, A, C;
    Eigen::SparseMatrix<double, Eigen::RowMajor> C_rm;
    Eigen::VectorXd                            q, b, d;
    NasoqConfig                                config;
    Eigen::VectorXd                            primal, dual_eq, dual_ineq, dual_ineq_final;
    std::vector<int>                           active_set;
    std::map<std::string, Nasoq::StatValue>    stats;
};
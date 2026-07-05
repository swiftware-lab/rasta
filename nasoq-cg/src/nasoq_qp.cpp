#include "nasoq_qp.hpp"

#include <algorithm>
#include <iostream>
#include <limits>
#include <tuple>

namespace {

std::string outer_label(const NasoqConfig& config)
{
    std::string base;
    switch (config.precond_kind) {
        case PreconditionerKind::CompleteLU:    base = "Nasoq-Outer-LU";       break;
        case PreconditionerKind::IncompleteILU: base = "Nasoq-Outer-ILU";      break;
        case PreconditionerKind::SuperILU:      base = "Nasoq-Outer-SuperILU"; break;
        default:                                base = "Nasoq-Outer";          break;
    }
    if (config.spmv_backend == SpMVBackend::CudaGPU)
        base += "-GPUSpMV";
    return base;
}

} 

NasoqOuterSolver::NasoqOuterSolver(const Eigen::SparseMatrix<double>& H,
                                     const Eigen::VectorXd&             q,
                                     const Eigen::SparseMatrix<double>& A,
                                     const Eigen::VectorXd&             b,
                                     const Eigen::SparseMatrix<double>& C,
                                     const Eigen::VectorXd&             d,
                                     const NasoqConfig&                 config)
    : H(H), q(q), A(A), b(b), C(C), d(d), config(config), C_rm(C)
{
    const int n      = H.rows();
    const int m_eq   = A.rows();
    const int m_ineq = C.rows();

    primal          = Eigen::VectorXd::Zero(n);
    dual_eq         = Eigen::VectorXd::Zero(m_eq);
    dual_ineq       = Eigen::VectorXd::Zero(0);
    dual_ineq_final = Eigen::VectorXd::Zero(m_ineq);

    stats["Solver Name"]              = outer_label(config);
    stats["Iterations"]               = 0;
    stats["Converged"]                = std::string("False");
    stats["PrimalConverged"]          = std::string("False");
    stats["Linear Solver Time (sec)"] = 0.0;
    stats["Memory Usage (bytes)"]     = 0.0;
    stats["stationarity"]             = 0.0;
    stats["primal_feasibility"]       = 0.0;
    stats["complementarity"]          = 0.0;
    stats["non_negativity"]           = 0.0;
}

Eigen::SparseMatrix<double> NasoqOuterSolver::build_C_active() const
{
    const int n     = C.cols();
    const int m_act = static_cast<int>(active_set.size());

    if (m_act == 0)
        return Eigen::SparseMatrix<double>(0, n);

    std::vector<Eigen::Triplet<double>> triplets;
    for (int i = 0; i < m_act; ++i) {
        const int orig = active_set[i];
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator
                it(C_rm, orig); it; ++it)
            triplets.emplace_back(i, it.col(), it.value());
    }

    Eigen::SparseMatrix<double> C_active(m_act, n);
    C_active.setFromTriplets(triplets.begin(), triplets.end());
    C_active.makeCompressed();
    return C_active;
}

Eigen::VectorXd NasoqOuterSolver::build_d_active() const
{
    const int m_act = static_cast<int>(active_set.size());
    Eigen::VectorXd d_act(m_act);
    for (int i = 0; i < m_act; ++i)
        d_act[i] = d[active_set[i]];
    return d_act;
}

Eigen::VectorXd NasoqOuterSolver::build_direction_rhs(int add_idx,
                                                        int m_act) const
{
    const int n    = H.rows();
    const int m_eq = A.rows();

    Eigen::VectorXd rhs = Eigen::VectorXd::Zero(n + m_eq + m_act);
    for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator
            it(C_rm, add_idx); it; ++it)
        rhs[it.col()] = it.value();
    return rhs;
}

std::tuple<double, int, int> NasoqOuterSolver::constraint_satisfaction() const
{
    const double tol = 1e-8;
    double max_viol  = 0.0;
    int    add_idx   = -1;
    int    num_viol  = 0;

    for (int i = 0; i < C.rows(); ++i) {
        if (std::find(active_set.begin(), active_set.end(), i)
                != active_set.end())
            continue;

        double cx = 0.0;
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator
                it(C_rm, i); it; ++it)
            cx += it.value() * primal[it.col()];

        const double viol = cx - d[i];
        if (viol > tol) {
            ++num_viol;
            if (viol > max_viol) { max_viol = viol; add_idx = i; }
        }
    }

    return {max_viol, add_idx, num_viol};
}

std::tuple<double, double, int>
NasoqOuterSolver::step_size(const Eigen::VectorXd& alpha,
                              const Eigen::VectorXd& mu,
                              int                    add_idx) const
{
    const double inf = std::numeric_limits<double>::infinity();
    const double eps = 1e-12;

    double t1      = inf;
    int    drp_idx = -1;
    for (int i = 0; i < static_cast<int>(active_set.size()); ++i) {
        if (mu[i] > eps) {
            const double ti = dual_ineq[i] / mu[i];
            if (ti < t1) { t1 = ti; drp_idx = i; }
        }
    }

    double t2 = inf;
    if (add_idx >= 0) {
        double c_alpha = 0.0;
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator
                it(C_rm, add_idx); it; ++it)
            c_alpha += it.value() * alpha[it.col()];

        if (c_alpha > eps) {
            double cx = 0.0;
            for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator
                    it(C_rm, add_idx); it; ++it)
                cx += it.value() * primal[it.col()];

            const double viol = cx - d[add_idx];
            if (viol > 0.0)
                t2 = viol / c_alpha;
        }
    }

    return {t1, t2, drp_idx};
}

void NasoqOuterSolver::update_dual_ineq_final()
{
    dual_ineq_final.setZero();
    for (int i = 0; i < static_cast<int>(active_set.size()); ++i)
        dual_ineq_final[active_set[i]] = dual_ineq[i];
}

void NasoqOuterSolver::drop_dual_row(int idx)
{
    const int n = static_cast<int>(dual_ineq.size());
    Eigen::VectorXd tmp(n - 1);
    tmp.head(idx)         = dual_ineq.head(idx);
    tmp.tail(n - idx - 1) = dual_ineq.tail(n - idx - 1);
    dual_ineq = tmp;
}

void NasoqOuterSolver::compute_and_store_kkt_stats(int num_violated)
{
    const int m_eq   = A.rows();
    const int m_ineq = C.rows();

    Eigen::VectorXd grad = H * primal + q;
    if (m_eq   > 0) grad += A.transpose() * dual_eq;
    if (m_ineq > 0) grad += C.transpose() * dual_ineq_final;
    const double stationarity = grad.norm();

    
    Eigen::VectorXd eq_res = (m_eq > 0)
        ? Eigen::VectorXd(A * primal - b)
        : Eigen::VectorXd(0);

    Eigen::VectorXd ineq_viol(0);
    if (m_ineq > 0) {
        const Eigen::VectorXd cx_d = C * primal - d;
        ineq_viol = cx_d.cwiseMax(0.0);
    }

    Eigen::VectorXd primal_res(eq_res.size() + ineq_viol.size());
    if (primal_res.size() > 0)
        primal_res << eq_res, ineq_viol;
    const double primal_feas = (primal_res.size() > 0) ? primal_res.norm() : 0.0;

    double complementarity = 0.0;
    if (m_ineq > 0) {
        const Eigen::VectorXd cx_d = C * primal - d;
        complementarity = (dual_ineq_final.array() * cx_d.array()).matrix().norm();
    }

    const double non_negativity = (m_ineq > 0)
        ? dual_ineq_final.cwiseMin(0.0).norm()
        : 0.0;

    stats["stationarity"]       = stationarity;
    stats["primal_feasibility"] = primal_feas;
    stats["complementarity"]    = complementarity;
    stats["non_negativity"]     = non_negativity;

    const bool kkt_ok = (stationarity    < config.tol &&
                         primal_feas     < config.tol &&
                         complementarity < config.tol &&
                         non_negativity  < config.tol);

    stats["Converged"]       = std::string(kkt_ok            ? "True" : "False");
    stats["PrimalConverged"] = std::string(num_violated <= 0 ? "True" : "False");
}

void NasoqOuterSolver::merge_inner_stats(
    const std::map<std::string, Nasoq::StatValue>& inner)
{
    auto get_dbl = [&](const std::string& key) -> double {
        auto it = inner.find(key);
        if (it == inner.end()) return 0.0;
        return std::visit([](auto&& v) -> double {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_arithmetic_v<T>) return static_cast<double>(v);
            else return 0.0;
        }, it->second);
    };

    if (auto* p = std::get_if<double>(&stats["Linear Solver Time (sec)"]))
        *p += get_dbl("Linear Solver Time (sec)");

    const double mem = get_dbl("Memory Usage (bytes)");
    if (auto* p = std::get_if<double>(&stats["Memory Usage (bytes)"]))
        *p = std::max(*p, mem);
}

OuterSolution NasoqOuterSolver::build_solution() const
{
    OuterSolution sol;
    sol.x = primal;
    sol.y = dual_eq;
    sol.z = dual_ineq_final;

    const auto* conv = std::get_if<std::string>(&stats.at("Converged"));
    sol.converged    = (conv && *conv == "True");

    const auto* iters = std::get_if<int>(&stats.at("Iterations"));
    sol.iterations   = iters ? *iters : 0;
    return sol;
}


bool NasoqOuterSolver::inner_direction_solve(int add_idx, Eigen::VectorXd& descent)
{
    const int n     = H.rows();
    const int m_eq  = A.rows();
    const int m_act = static_cast<int>(active_set.size());

    const Eigen::SparseMatrix<double> C_active = build_C_active();
    const Eigen::VectorXd             d_active = build_d_active();

    Eigen::SparseMatrix<double> A_stacked(m_eq + m_act, n);
    {
        std::vector<Eigen::Triplet<double>> trips;
        for (int kk = 0; kk < A.outerSize(); ++kk)
            for (Eigen::SparseMatrix<double>::InnerIterator it(A, kk); it; ++it)
                trips.emplace_back(it.row(), it.col(), it.value());
        for (int kk = 0; kk < C_active.outerSize(); ++kk)
            for (Eigen::SparseMatrix<double>::InnerIterator it(C_active, kk); it; ++it)
                trips.emplace_back(m_eq + it.row(), it.col(), it.value());
        A_stacked.setFromTriplets(trips.begin(), trips.end());
        A_stacked.makeCompressed();
    }

    Eigen::VectorXd b_stacked(m_eq + m_act);
    if (m_eq  > 0) b_stacked.head(m_eq)  = b;
    if (m_act > 0) b_stacked.tail(m_act) = d_active;

    Eigen::SparseMatrix<double> C_empty(0, n);
    Eigen::VectorXd             d_empty(0);

    NasoqCG inner(H, q, A_stacked, b_stacked, C_empty, d_empty, config);
    const Eigen::SparseMatrix<double, Eigen::RowMajor> KKT = inner.constructKKT();

    Eigen::VectorXd dir_rhs = Eigen::VectorXd::Zero(n + m_eq + m_act);
    if (add_idx >= 0) {
        for (Eigen::SparseMatrix<double, Eigen::RowMajor>::InnerIterator
                it(C_rm, add_idx); it; ++it)
            dir_rhs[it.col()] = it.value();
    }

    descent = inner.solve_system(KKT, dir_rhs);
    merge_inner_stats(inner.get_stats());

    if (descent.size() == 0 || !descent.allFinite() || descent.norm() > 1e8)
        return false;

    return true;
}

OuterSolution NasoqOuterSolver::solve()
{
    const int n    = H.rows();
    const int m_eq = A.rows();

    active_set.clear();
    dual_ineq       = Eigen::VectorXd::Zero(0);
    dual_ineq_final = Eigen::VectorXd::Zero(C.rows());

    {
        Eigen::SparseMatrix<double> C_empty(0, H.cols());
        Eigen::VectorXd             d_empty(0);
        NasoqCG inner(H, q, A, b, C_empty, d_empty, config);
        inner.solve();
        primal  = inner.get_primal();
        dual_eq = inner.get_dual_eq();
        merge_inner_stats(inner.get_stats());
    }

    auto [err0, add_idx, num_violated] = constraint_satisfaction();

    int k = 0;
    while (num_violated > 0 && k < config.max_iter) {
        const int m_act = static_cast<int>(active_set.size());

        Eigen::VectorXd descent;
        if (!inner_direction_solve(add_idx, descent)) {
            std::cerr << "Outer iter " << k
                      << ": inner direction solve failed/singular. Stopping.\n";
            break;
        }

        const Eigen::VectorXd alpha = descent.head(n);
        const Eigen::VectorXd pi    = descent.segment(n, m_eq);
        const Eigen::VectorXd mu    = descent.tail(m_act);

        auto [t1, t2, drp_idx] = step_size(alpha, mu, add_idx);
        const double t = std::min(t1, t2);

        if (!std::isfinite(t)) {
            update_dual_ineq_final();
            break;
        }

        if (t == t1 && !std::isfinite(t2)) {
            dual_eq   -= t * pi;
            dual_ineq -= t * mu;
            update_dual_ineq_final();
            active_set.erase(active_set.begin() + drp_idx);
            drop_dual_row(drp_idx);

        } else {
            primal  -= t * alpha;
            dual_eq -= t * pi;

            if (t == t2) {
                Eigen::VectorXd new_dual(m_act + 1);
                new_dual.head(m_act) = dual_ineq - t * mu;
                new_dual[m_act]      = t;  
                dual_ineq = new_dual;
                active_set.push_back(add_idx);
            } else {
                update_dual_ineq_final();
                active_set.erase(active_set.begin() + drp_idx);
                drop_dual_row(drp_idx);
            }
        }

        ++k;
        std::tie(err0, add_idx, num_violated) = constraint_satisfaction();
    }

    update_dual_ineq_final();
    stats["Iterations"] = k;


    compute_and_store_kkt_stats(num_violated);
    stats["Converged"] = std::string(num_violated <= 0 ? "True" : "False");

    std::cout << "[Outer] Done: k=" << k
              << "  converged(primal)=" << (num_violated <= 0 ? "True" : "False")
              << "  num_violated="      << num_violated << "\n";

    return build_solution();
}

const std::map<std::string, Nasoq::StatValue>&
NasoqOuterSolver::get_stats() const { return stats; }
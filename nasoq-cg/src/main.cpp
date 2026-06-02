#include "nasoq_cg.hpp"
#include "utils.hpp"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <variant>
#include <vector>

namespace fs = std::filesystem;

// ---------------------------------------------------------------------------
// CSV logging
// ---------------------------------------------------------------------------

static void write_log_row(const fs::path&                                  yaml_file,
                           const NasoqConfig&                               config,
                           const std::map<std::string, Nasoq::StatValue>&   stats,
                           const std::map<std::string, double>&             kkt,
                           double                                           total_time)
{
    const std::string log_path = "../../logs/solver_log.csv";
    fs::create_directories(fs::path(log_path).parent_path());

    const bool file_exists = fs::exists(log_path);
    std::ofstream log(log_path, std::ios::app);
    if (!log.is_open()) {
        std::cerr << "Warning: could not open log file for writing.\n";
        return;
    }

    if (!file_exists) {
        log << "QP Problem Name,Solver Name,Converged,Iterations,"
               "Total Time (sec),Linear Solver Time (sec),Preconditioner Time (sec),"
               "Memory Usage (bytes),Fill Factor,Sparsification Threshold,"
               "Max Iterations,Tolerance,Diagonal Perturbation,GMRES Restart,"
               "Linear Solver Max Iter,stationarity,primal_feasibility,"
               "complementarity,non_negativity\n";
    }

    auto get_str = [&](const std::string& key) -> std::string {
        auto it = stats.find(key);
        if (it == stats.end()) return "N/A";
        return std::visit([](auto&& v) -> std::string {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_same_v<T, std::string>) return v;
            else return std::to_string(v);
        }, it->second);
    };

    auto get_dbl = [&](const std::string& key) -> double {
        auto it = stats.find(key);
        if (it == stats.end()) return 0.0;
        return std::visit([](auto&& v) -> double {
            using T = std::decay_t<decltype(v)>;
            if constexpr (std::is_arithmetic_v<T>) return static_cast<double>(v);
            else return 0.0;
        }, it->second);
    };

    const std::string converged =
        (get_str("Linear Convergence") == "Success") ? "True" : "False";

    log << yaml_file.filename().string()                       << ","
        << get_str("Solver Name")                              << ","
        << converged                                           << ","
        << get_str("Iterations")                               << ","
        << total_time                                          << ","
        << get_dbl("Linear Solver Time (sec)")                 << ","
        << get_dbl("Preconditioner Time (sec)")                << ","
        << static_cast<int>(get_dbl("Memory Usage (bytes)"))  << ","
        << config.fill_factor                                  << ","
        << config.sparsification_threshold                     << ","
        << config.max_iter                                     << ","
        << config.tol                                          << ","
        << config.diag_perturb                                 << ","
        << config.gmres_restart                                << ","
        << config.linear_solve_max_iter                        << ","
        << kkt.at("stationarity")                              << ","
        << kkt.at("primal_feasibility")                        << ","
        << kkt.at("complementarity")                           << ","
        << kkt.at("non_negativity")                            << "\n";
}

// ---------------------------------------------------------------------------
// Per-file driver
// ---------------------------------------------------------------------------

static void run_solver_on_file(const fs::path& yaml_file) {
    std::cout << "\n================================================================\n"
              << "PROCESSING: " << yaml_file.filename().string() << "\n"
              << "================================================================\n";

    try {
        Eigen::SparseMatrix<double> H, A, C;
        Eigen::VectorXd             q, b, d;

        load_qp_problem(yaml_file.string(), H, q, A, b, C, d);

        // Drop structural zeros before passing to solver
        // verify for debugging that we don't have any zero entries that are actually stored as nonzeros
        auto prune_zeros = [](Eigen::SparseMatrix<double>& M) {
            M.prune([](int, int, double v) { return v != 0.0; });
            M.makeCompressed();
        };
        prune_zeros(H); prune_zeros(A); prune_zeros(C);

        std::cout << "  H: " << H.rows() << "x" << H.cols() << "  nnz=" << H.nonZeros() << "\n"
                  << "  q: " << q.size()  << "x1\n"
                  << "  A: " << A.rows() << "x" << A.cols() << "  nnz=" << A.nonZeros() << "\n"
                  << "  b: " << b.size()  << "x1\n"
                  << "  C: " << C.rows() << "x" << C.cols() << "  nnz=" << C.nonZeros() << "\n"
                  << "  d: " << d.size()  << "x1\n";

        // Define the parameter sweeps based on final_log.csv
        std::vector<int> fill_factors = {4, 10};
        std::vector<double> sparsification_thresholds = {0.0001, 0.01};
        std::vector<int> linear_solve_max_iters = {5, 10, 20};

        // Iterate through all combinations
        for (int ff : fill_factors) {
            for (double st : sparsification_thresholds) {
                for (int max_iter : linear_solve_max_iters) {
                    
                    std::cout << "\n  -> Running Config: Fill Factor=" << ff 
                              << ", Sparsification Threshold=" << st 
                              << ", Linear Max Iter=" << max_iter << "...\n";

                    const NasoqConfig config{
                        .max_iter                 = 1000,
                        .tol                      = 1e-6,
                        .verbose                  = false,
                        .diag_perturb             = 1e-8,
                        .fill_factor              = ff,
                        .sparsification_threshold = st,
                        .linear_solve_max_iter    = max_iter,
                        .gmres_restart            = 4,
                    };

                    // Re-instantiate the solver for each fresh run
                    NasoqCG solver(H, q, A, b, C, d, config);

                    const auto t0 = std::chrono::high_resolution_clock::now();
                    solver.solve();
                    const double solve_time =
                        std::chrono::duration<double>(
                            std::chrono::high_resolution_clock::now() - t0).count();

                    const auto kkt = kkt_conditions(
                        solver.get_primal(), solver.get_dual_eq(), solver.get_dual_ineq(),
                        H, q, A, b, C, d);

                    write_log_row(yaml_file, config, solver.get_stats(), kkt, solve_time);
                }
            }
        }

    } catch (const std::exception& e) {
        std::cerr << "Error processing " << yaml_file.filename().string()
                  << ": " << e.what() << "\n";
    }
}

// ---------------------------------------------------------------------------
// Entry point
// ---------------------------------------------------------------------------

int main(int argc, char* argv[]) {
    const std::string target_path = (argc > 1) ? argv[1] : "../../data";
    const fs::path target(target_path);

    if (!fs::exists(target)) {
        std::cerr << "Path not found: " << fs::absolute(target) << "\n";
        return 1;
    }

    if (fs::is_directory(target)) {
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(target)) {
            if (!entry.is_regular_file()) continue;
            const auto ext = entry.path().extension().string();
            if (ext == ".yml" || ext == ".yaml")
                files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());

        if (files.empty()) {
            std::cerr << "No .yml/.yaml files found in " << target << "\n";
            return 0;
        }

        std::cout << "Found " << files.size() << " file(s) to process.\n";
        for (const auto& f : files)
            run_solver_on_file(f);
    } else {
        run_solver_on_file(target);
    }

    std::cout << "\nDone.\n";
    return 0;
}
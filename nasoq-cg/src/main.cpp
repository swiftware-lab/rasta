#include "nasoq_cg.hpp"
#include "nasoq_qp.hpp"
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

static void write_log_row(const fs::path&                                file_path,
                           const NasoqConfig&                             config,
                           const std::map<std::string, Nasoq::StatValue>& stats,
                           const std::map<std::string, double>&           kkt,
                           double                                         total_time,
                           const std::string&                             solver_name,
                           const std::string&                             cg_implementation)
{
    // Separate logs per SpMV backend so GPU runs don't overwrite the CPU baseline.
    const std::string log_path =
        (config.spmv_backend == SpMVBackend::CudaGPU)
            ? "../../logs/solver_log_gpu.csv"
            : "../../logs/solver_log.csv";

    fs::create_directories(fs::path(log_path).parent_path());
    const bool file_exists = fs::exists(log_path);
    std::ofstream log(log_path, std::ios::app);
    if (!log.is_open()) {
        std::cerr << "Warning: could not open log file for writing.\n";
        return;
    }

    if (!file_exists) {
        log << "QP Problem Name,Solver Name,CG Implementation,"
               "Converged,PrimalConverged,Iterations,"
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

    const std::string converged        = get_str("Converged");
    const std::string primal_converged = get_str("PrimalConverged");

    log << file_path.filename().string()                           << ","
        << solver_name                                             << ","
        << cg_implementation                                       << ","
        << (converged        == "True" ? "True" : "False")        << ","
        << (primal_converged == "True" ? "True" : "False")        << ","
        << get_str("Iterations")                                   << ","
        << total_time                                              << ","
        << get_dbl("Linear Solver Time (sec)")                     << ","
        << get_dbl("Preconditioner Time (sec)")                    << ","
        << static_cast<long long>(get_dbl("Memory Usage (bytes)")) << ","
        << config.fill_factor                                      << ","
        << config.sparsification_threshold                         << ","
        << config.max_iter                                         << ","
        << config.tol                                              << ","
        << config.diag_perturb                                     << ","
        << config.gmres_restart                                    << ","
        << config.linear_solve_max_iter                            << ","
        << kkt.at("stationarity")                                  << ","
        << kkt.at("primal_feasibility")                            << ","
        << kkt.at("complementarity")                               << ","
        << kkt.at("non_negativity")                                << "\n";
}

// Stable-sorts the entire log file by Solver Name after a successful run.
static void sort_log_file_by_solver_name(const std::string& log_path)
{
    if (!fs::exists(log_path)) return;

    std::ifstream in(log_path);
    if (!in.is_open()) return;

    std::string header;
    if (!std::getline(in, header)) return;

    std::vector<std::string> data_lines;
    std::string line;
    while (std::getline(in, line))
        if (!line.empty()) data_lines.push_back(line);
    in.close();

    auto solver_name_of = [](const std::string& l) -> std::string {
        const size_t a = l.find(',');
        if (a == std::string::npos) return "";
        const size_t b = l.find(',', a + 1);
        return l.substr(a + 1, (b == std::string::npos ? l.size() : b) - a - 1);
    };

    std::stable_sort(data_lines.begin(), data_lines.end(),
        [&](const std::string& a, const std::string& b) {
            return solver_name_of(a) < solver_name_of(b);
        });

    std::ofstream out(log_path, std::ios::trunc);
    if (!out.is_open()) {
        std::cerr << "Warning: could not reopen log file to write sorted output.\n";
        return;
    }
    out << header << "\n";
    for (const auto& l : data_lines) out << l << "\n";
}


static std::string precond_kind_label(PreconditionerKind kind)
{
    switch (kind) {
        case PreconditionerKind::CompleteLU:    return "CompleteLU";
        case PreconditionerKind::IncompleteILU: return "IncompleteILU";
        case PreconditionerKind::SuperILU:      return "SuperILU";
    }
    return "Unknown";
}

static std::string get_solver_name(const std::map<std::string, Nasoq::StatValue>& stats)
{
    auto it = stats.find("Solver Name");
    if (it == stats.end()) return "Unknown";
    if (const auto* s = std::get_if<std::string>(&it->second)) return *s;
    return "Unknown";
}

static void run_solver_on_file(const fs::path& file_path)
{
    std::cout << "\n================================================================\n"
              << "PROCESSING: " << file_path.filename().string() << "\n"
              << "================================================================\n";

    try {
        Eigen::SparseMatrix<double> H, A, C;
        Eigen::VectorXd             q, b, d;

        load_qp_problem(file_path.string(), H, q, A, b, C, d);

        auto prune_zeros = [](Eigen::SparseMatrix<double>& M) {
            if (M.size() > 0) {
                M.prune([](int, int, double v) { return v != 0.0; });
                M.makeCompressed();
            }
        };
        prune_zeros(H); prune_zeros(A); prune_zeros(C);

        std::cout << "  H: " << H.rows() << "x" << H.cols() << "  nnz=" << H.nonZeros() << "\n"
                  << "  q: " << q.size()  << "x1\n"
                  << "  A: " << A.rows() << "x" << A.cols() << "  nnz=" << A.nonZeros() << "\n"
                  << "  b: " << b.size()  << "x1\n"
                  << "  C: " << C.rows() << "x" << C.cols() << "  nnz=" << C.nonZeros() << "\n"
                  << "  d: " << d.size()  << "x1\n";

        const std::vector<int>                fill_factors              = {4, 6, 8};
const std::vector<double>             sparsification_thresholds = {1e-6, 1e-4, 1e-2};
const std::vector<int>                max_iters                 = {10, 20, 30, 40};
const std::vector<PreconditionerKind> precond_kinds             = {
    PreconditionerKind::CompleteLU,
    PreconditionerKind::IncompleteILU,
    PreconditionerKind::SuperILU,
};

// SpMV backends. CPU-only build runs just EigenCPU; CUDA build adds CudaGPU.
std::vector<SpMVBackend> spmv_backends = { SpMVBackend::EigenCPU };
#ifdef USE_CUDA
spmv_backends.push_back(SpMVBackend::CudaGPU);
#endif

for (SpMVBackend backend : spmv_backends) {
    for (PreconditionerKind pk : precond_kinds) {
        std::string cg_impl = precond_kind_label(pk);
        if (backend == SpMVBackend::CudaGPU)        
            cg_impl += "-GPUSpMV";

        for (int ff : fill_factors) {
            for (double st : sparsification_thresholds) {
                for (int ites : max_iters) {
                    NasoqConfig config;
                    config.max_iter                 = ites;
                    config.linear_solve_max_iter    = ites;
                    config.tol                      = 1e-6;
                    config.diag_perturb             = 1e-8;
                    config.fill_factor              = ff;
                    config.sparsification_threshold = st;
                    config.precond_kind             = pk;
                    config.spmv_backend             = backend;   // <-- THE MISSING LINE

                    NasoqOuterSolver solver(H, q, A, b, C, d, config);
                    const std::string s_name = get_solver_name(solver.get_stats());

                    std::cout << "\n  -> [" << s_name << "]"
                              << "  ff=" << ff << "  st=" << st
                              << "  iter=" << ites << "\n";

                    const auto t0 = std::chrono::high_resolution_clock::now();
                    const OuterSolution sol = solver.solve();
                    const double solve_time = std::chrono::duration<double>(
                        std::chrono::high_resolution_clock::now() - t0).count();

                    const auto kkt = kkt_conditions(
                        sol.x, sol.y, sol.z, H, q, A, b, C, d);

                    write_log_row(file_path, config, solver.get_stats(),
                                  kkt, solve_time, s_name, cg_impl);
                }
            }
        }
    }
}

    } catch (const std::exception& e) {
        std::cerr << "Error processing " << file_path.filename().string()
                  << ": " << e.what() << "\n";
    }
}

int main(int argc, char* argv[])
{
    const fs::path target = (argc > 1) ? argv[1] : "../../data2";

    if (!fs::exists(target)) {
        std::cerr << "Path not found: " << fs::absolute(target) << "\n";
        return 1;
    }

    if (fs::is_directory(target)) {
        std::vector<fs::path> files;
        for (const auto& entry : fs::directory_iterator(target)) {
            if (!entry.is_regular_file()) continue;
            const auto ext = entry.path().extension().string();
            if (ext == ".yml" || ext == ".yaml" || ext == ".smp")
                files.push_back(entry.path());
        }
        std::sort(files.begin(), files.end());

        if (files.empty()) {
            std::cerr << "No .yml/.yaml/.smp files found in " << target << "\n";
            return 0;
        }

        std::cout << "Found " << files.size() << " file(s) to process.\n";
        for (const auto& f : files)
            run_solver_on_file(f);
    } else {
        run_solver_on_file(target);
    }

    sort_log_file_by_solver_name("../../logs/solver_log.csv");
    #ifdef USE_CUDA
    sort_log_file_by_solver_name("../../logs/solver_log_gpu.csv");
    #endif
    std::cout << "\nDone.\n";
    return 0;
}
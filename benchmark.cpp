//
// Created by xuy280 on 1/19/26.
//
#include "benchmark/benchmark.h"
#include "ICP.h"
#include "ICP_test.h"
#include "ICP_helper.h"
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>
//#include <crt/math_functions.h>


using Matrix2 = std::array<std::array<double, 2>, 2>;

//path from run.sh
static std::string g_p_path;
static std::string g_q_path;
static int g_iteration;


static void ICP_SVD_NAIVE_NN(benchmark::State& state) {
  const int iteration = g_iteration;

  // Use paths provided by run.sh / CLI
  const std::string& p_path = g_p_path;
  const std::string& q_path = g_q_path;

  // pre-check path
  if (p_path.empty() || q_path.empty()) {
    state.SkipWithError("Missing --p and/or --q. Example: ./cps_compiler --p P.csv --q Q.csv");
    return;
  }
  if (!std::filesystem::exists(p_path)) {
    state.SkipWithError(("EE Missing file: " + p_path).c_str());
    return;
  }
  if (!std::filesystem::exists(q_path)) {
    state.SkipWithError(("EE Missing file: " + q_path).c_str());
    return;
  }

  // Load once (not timed)
  PointArray P, Q;
  try {
    P = read_from_csv(p_path);
    Q = read_from_csv(q_path);
  } catch (const std::exception& e) {
    state.SkipWithError(e.what());
    return;
  }

  const auto psize = get_point_array_size(P);
  const auto qsize = get_point_array_size(Q);
  if (psize == 0 || qsize == 0) {
    state.SkipWithError("P or Q is empty after read_from_csv");
    return;
  }

  state.counters["P_size"] = psize;
  state.counters["Q_size"] = qsize;
  state.counters["ICP_iteration"] = static_cast<double>(iteration);

  for (auto _ : state) {
    // Exclude setup from timing (optional but cleaner)
    state.PauseTiming();

    std::vector<int> exclude_indices;
    std::vector<double> norm;

    auto [center_Q, shifted_Q] = center_data(Q, exclude_indices);
    auto P_copy = P;

    state.ResumeTiming();

    for (int i = 0; i < iteration; i++) {
      auto [center_P, shifted_P] = center_data(P_copy, exclude_indices);
      std::vector<int> NN = NN_Naive(shifted_P, shifted_Q);

      if (i == 0) {
        norm.push_back(PC_norm(shifted_P, shifted_Q));
      }

      auto [cov, exclude] =
          compute_cross_covariance(shifted_P, shifted_Q, NN, 100.0);
      exclude_indices = exclude;

      auto [U, S, V_T] = SVD(cov);
      auto [R, t] = R_t(U, V_T, center_P, center_Q);
      P_copy = R_t_correction(P_copy, R, t);

      norm.push_back(PC_norm(P_copy, Q));
    }

    benchmark::DoNotOptimize(P_copy);
    benchmark::DoNotOptimize(norm);

    // Record scalar quality metrics (vector cannot go into counters)
    state.counters["Initial_norm"] = norm.front();
    state.counters["Final_norm"]   = norm.back();
    state.counters["Min_norm"]     = *std::min_element(norm.begin(), norm.end());
  }
}


// Keep your registration; ArgsProduct is fine even if unused.
// (If you don't need it, you can remove ArgsProduct(...) entirely.)
BENCHMARK(ICP_SVD_NAIVE_NN)
  ->Unit(benchmark::kMicrosecond)
  ->Iterations(1)
  ->Repetitions(5);


int main(int argc, char** argv) {
  // Parse our custom args first (before benchmark eats args)
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--p" && i + 1 < argc) {
      g_p_path = argv[++i];
    }
    else if (arg == "--q" && i + 1 < argc) {
      g_q_path = argv[++i];
    }
    else if (arg == "--iteration" && i + 1 < argc) {
      g_iteration = std::stoi(argv[++i]);
    }
  }

  // Let Google Benchmark parse its flags
  ::benchmark::Initialize(&argc, argv);

  // Optional: if user forgot paths, show a helpful message and still run (will SkipWithError)
  if (g_p_path.empty() || g_q_path.empty()) {
    std::cerr << "Usage:\n"
              << "  ./cps_compiler --p <P.csv> --q <Q.csv> "
              << "[--benchmark_out=out.json --benchmark_out_format=json ...]\n";
  }

  ::benchmark::RunSpecifiedBenchmarks();
  ::benchmark::Shutdown();
  return 0;
}
//
// Created by xuy280 on 1/19/26.
//
#include "benchmark/benchmark.h"
#include "ICP.h"
#include "ICP_test.h"

#include <iostream>


using Matrix2 = std::array<std::array<double, 2>, 2>;

static void ICP_SVD_NAIVE_NN(benchmark::State &state) {

}


BENCHMARK(ICP_SVD_NAIVE_NN)->ArgsProduct({benchmark::CreateDenseRange(0, 3, 1), {1}})->Unit(benchmark::kMicrosecond)
  ->Iterations(1)
  ->Repetitions(5);




BENCHMARK_MAIN();
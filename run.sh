#!/bin/bash
set -e

EXEC=cmake-build-debug/cps_compiler
OUT_DIR=results
mkdir -p "${OUT_DIR}"

"${EXEC}" \
  --p ./data/linear_wall_P.csv \
  --q ./data/linear_wall_Q.csv \
  --iteration 10 \
  --benchmark_out="${OUT_DIR}/result.json" \
  --benchmark_out_format=json \
  --benchmark_repetitions=5 \
  --benchmark_report_aggregates_only=true
#!/usr/bin/env bash
# Build and run the single-process RAS MPC ablation; summarize work + timing.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD="${ROOT}/build"
OUT_DIR="${ROOT}/results/mpc_ablation_solid"
mkdir -p "${OUT_DIR}"

if [[ ! -f "${BUILD}/CMakeCache.txt" ]]; then
  cmake -S "${ROOT}" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release
fi
if ! cmake --build "${BUILD}" --target ras_mpc_ablation -j 2>&1; then
  cmake -S "${ROOT}" -B "${BUILD}" -DCMAKE_BUILD_TYPE=Release
  cmake --build "${BUILD}" --target ras_mpc_ablation -j
fi

REPEATS="${1:-5}"
STEPS_CSV="${OUT_DIR}/steps_r${REPEATS}.csv"
SUMMARY="${OUT_DIR}/summary_r${REPEATS}.json"

"${BUILD}/ras/ras_mpc_ablation" --out "${STEPS_CSV}" --repeats "${REPEATS}"
python3 "${ROOT}/ras/bench/summarize_mpc_ablation.py" "${STEPS_CSV}" --json-out "${SUMMARY}"

echo ""
echo "Per-step log: ${STEPS_CSV}"
echo "Summary:      ${SUMMARY}"

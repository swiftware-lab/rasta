#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT"

NPROC="$(getconf _NPROCESSORS_ONLN 2>/dev/null || nproc 2>/dev/null || echo 4)"

rm -rf build
cmake -S . -B build
cmake --build build -j"${NPROC}"

echo "OK: ${ROOT}/build/ras/ras_desktop_bench"

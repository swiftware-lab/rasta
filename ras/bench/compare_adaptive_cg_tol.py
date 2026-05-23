#!/usr/bin/env python3
"""Compare RAS baseline, Schur CG cap, and adaptive CG tolerance (warm-start on).

Runs four configurations on the same closed-loop tight (12,4,80) replay:
  baseline   - fixed cg_tol, no cap
  cap5       - max_schur_cg_iters=5
  adaptive   - cg_tol_adaptive=1 (loose after add + outer ramp)
  cap5+adapt - both
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import pandas as pd

_REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_BUILD = os.path.join(_REPO, "build")
_BIN = os.path.join(_BUILD, "ras_benchmark")
_PROB = os.path.join(
    _REPO, "benchmark", "problems", "prob_nx12_nu4_N80_seed11_tight"
)
_OUT_DIR = os.path.join(_REPO, "results", "adaptive_cg_tol_ablation")

CONFIGS = [
    ("baseline", {"max_schur_cg_iters": 0, "cg_tol_adaptive": 0}),
    ("cap5", {"max_schur_cg_iters": 5, "cg_tol_adaptive": 0}),
    (
        "adaptive",
        {
            "max_schur_cg_iters": 0,
            "cg_tol_adaptive": 1,
            "cg_tol_loose": 1e-2,
            "cg_tol_tight": 0.0,
            "cg_tol_ramp_outer_iters": 5,
        },
    ),
    (
        "cap5_adaptive",
        {
            "max_schur_cg_iters": 5,
            "cg_tol_adaptive": 1,
            "cg_tol_loose": 1e-2,
            "cg_tol_tight": 0.0,
            "cg_tol_ramp_outer_iters": 5,
        },
    ),
]


def run(cmd: list[str], cwd: str | None = None) -> None:
    print("[cmd]", " ".join(cmd))
    if subprocess.run(cmd, cwd=cwd).returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def build() -> None:
    os.makedirs(_BUILD, exist_ok=True)
    if not os.path.isfile(os.path.join(_BUILD, "CMakeCache.txt")):
        run(["cmake", "..", "-DCMAKE_BUILD_TYPE=Release"], cwd=_BUILD)
    run(["cmake", "--build", ".", "--target", "ras_benchmark", "-j"], cwd=_BUILD)


def run_config(name: str, opts: dict[str, float | int]) -> dict:
    os.makedirs(_OUT_DIR, exist_ok=True)
    out_csv = os.path.join(_OUT_DIR, f"bench_qp_{name}.csv")
    cmd = [
        _BIN,
        "--problem",
        _PROB,
        "--out-csv",
        out_csv,
        "--mem-csv",
        out_csv.replace("bench_qp", "bench_mem"),
        "--solvers",
        "RAS",
        "--warm-start",
        "1",
        "--repeats",
        "1",
        "--eps-abs",
        "1e-3",
        "--max-iter",
        "4000",
        "--cg-max-iter",
        "200",
        "--cg-tol",
        "1e-4",
        "--max-schur-cg-iters",
        str(int(opts.get("max_schur_cg_iters", 0))),
        "--cg-tol-adaptive",
        str(int(opts.get("cg_tol_adaptive", 0))),
    ]
    if opts.get("cg_tol_adaptive", 0):
        cmd += [
            "--cg-tol-loose",
            str(opts.get("cg_tol_loose", 1e-2)),
            "--cg-tol-tight",
            str(opts.get("cg_tol_tight", 0.0)),
            "--cg-tol-ramp-outer-iters",
            str(int(opts.get("cg_tol_ramp_outer_iters", 5))),
        ]
    run(cmd)
    df = pd.read_csv(out_csv)
    df = df[df["solver"] == "RAS"]
    return {
        "name": name,
        "n_steps": int(len(df)),
        "median_solve_us": float(df["solve_time_us"].median()),
        "p95_solve_us": float(df["solve_time_us"].quantile(0.95)),
        "max_solve_us": float(df["solve_time_us"].max()),
        "median_iterations": float(df["iterations"].median()),
        "median_obj_gap": float(df["obj_gap"].median()),
        "frac_converged": float(df["converged"].mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    if not os.path.isdir(_PROB):
        raise SystemExit(f"missing problem dir: {_PROB}")

    if not args.skip_build:
        build()

    runs = [run_config(name, opts) for name, opts in CONFIGS]
    report = {"problem": os.path.basename(_PROB), "warm_start": 1, "runs": runs}
    out_json = os.path.join(_OUT_DIR, "summary.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()

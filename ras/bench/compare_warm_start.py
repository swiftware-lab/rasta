#!/usr/bin/env python3
"""A/B RAS warm-start on a closed-loop MPC replay (same matrices as riccati_lti_data.h).

Generates prob_nx12_nu4_N80 if missing, rebuilds ras_benchmark, runs cold (warm_start=0)
and warm (warm_start=1) with --repeats 1 so timing reflects MPC-step carry-over only.
Writes summary JSON under results/warm_start_ablation/.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import pandas as pd

_REPO = os.path.normpath(os.path.join(os.path.dirname(__file__), "..", ".."))
_BENCH_SCRIPTS = os.path.join(_REPO, "benchmark", "scripts")
_PROBLEMS = os.path.join(_REPO, "benchmark", "problems")
_BUILD = os.path.join(_REPO, "build")
_BIN = os.path.join(_BUILD, "ras_benchmark")
_RAS_HEADER = os.path.join(_REPO, "ras", "include", "riccati_lti_data.h")
_OUT_DIR = os.path.join(_REPO, "results", "warm_start_ablation")

NX, NU, NH, NSIM = 12, 4, 80, 200
SEED = 11
DIFFICULTIES = ("tight", "loose")


def run(cmd: list[str], cwd: str | None = None) -> None:
    print("[cmd]", " ".join(cmd))
    r = subprocess.run(cmd, cwd=cwd)
    if r.returncode != 0:
        raise SystemExit(f"failed: {' '.join(cmd)}")


def ensure_problem(difficulty: str) -> str:
    name = f"prob_nx{NX}_nu{NU}_N{NH}_seed{SEED}_{difficulty}"
    prob_dir = os.path.join(_PROBLEMS, name)
    if not os.path.isdir(prob_dir):
        run(
            [
                sys.executable,
                os.path.join(_BENCH_SCRIPTS, "gen_problem.py"),
                "--out-dir",
                prob_dir,
                "--name",
                name,
                "--nx",
                str(NX),
                "--nu",
                str(NU),
                "--Nh",
                str(NH),
                "--Nsim",
                str(NSIM),
                "--seed",
                str(SEED),
                "--difficulty",
                difficulty,
            ]
        )
    return prob_dir


def regen_ras_header(prob_dir: str) -> None:
    run(
        [
            sys.executable,
            os.path.join(_REPO, "ras", "scripts", "gen_riccati_lti.py"),
            prob_dir,
            _RAS_HEADER,
        ]
    )


def build_benchmark() -> None:
    os.makedirs(_BUILD, exist_ok=True)
    if not os.path.isfile(os.path.join(_BUILD, "CMakeCache.txt")):
        run(["cmake", "..", "-DCMAKE_BUILD_TYPE=Release"], cwd=_BUILD)
    run(["cmake", "--build", ".", "--target", "ras_benchmark", "-j"], cwd=_BUILD)


def run_case(prob_dir: str, warm: int, out_csv: str) -> None:
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    run(
        [
            _BIN,
            "--problem",
            prob_dir,
            "--out-csv",
            out_csv,
            "--mem-csv",
            out_csv.replace("bench_qp", "bench_mem"),
            "--solvers",
            "RAS",
            "--warm-start",
            str(warm),
            "--repeats",
            "1",
            "--eps-abs",
            "1e-3",
            "--max-iter",
            "4000",
        ]
    )


def summarize(csv_path: str) -> dict:
    df = pd.read_csv(csv_path)
    df = df[df["solver"] == "RAS"]
    return {
        "n_steps": int(len(df)),
        "median_solve_us": float(df["solve_time_us"].median()),
        "mean_solve_us": float(df["solve_time_us"].mean()),
        "p95_solve_us": float(df["solve_time_us"].quantile(0.95)),
        "max_solve_us": float(df["solve_time_us"].max()),
        "median_iterations": float(df["iterations"].median()),
        "mean_iterations": float(df["iterations"].mean()),
        "median_n_active": float(df["n_active"].median()),
        "frac_converged": float(df["converged"].mean()),
        "median_obj_gap": float(df["obj_gap"].median()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--difficulty",
        choices=DIFFICULTIES,
        default="tight",
        help="tight activates more constraints → warm-start effect is clearer",
    )
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    prob_dir = ensure_problem(args.difficulty)
    if not args.skip_build:
        regen_ras_header(prob_dir)
        build_benchmark()

    os.makedirs(_OUT_DIR, exist_ok=True)
    tag = f"nx{NX}_nu{NU}_N{NH}_seed{SEED}_{args.difficulty}"
    cold_csv = os.path.join(_OUT_DIR, f"bench_qp_cold_{tag}.csv")
    warm_csv = os.path.join(_OUT_DIR, f"bench_qp_warm_{tag}.csv")

    run_case(prob_dir, warm=0, out_csv=cold_csv)
    run_case(prob_dir, warm=1, out_csv=warm_csv)

    cold = summarize(cold_csv)
    warm = summarize(warm_csv)
    speedup = cold["median_solve_us"] / warm["median_solve_us"] if warm["median_solve_us"] > 0 else 0.0
    iter_ratio = (
        cold["median_iterations"] / warm["median_iterations"]
        if warm["median_iterations"] > 0
        else 0.0
    )

    report = {
        "problem": os.path.basename(prob_dir),
        "nx": NX,
        "nu": NU,
        "Nh": NH,
        "Nsim": NSIM,
        "difficulty": args.difficulty,
        "cold": cold,
        "warm": warm,
        "median_time_speedup_cold_over_warm": speedup,
        "median_iter_ratio_cold_over_warm": iter_ratio,
    }
    out_json = os.path.join(_OUT_DIR, f"summary_{tag}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(json.dumps(report, indent=2))
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()

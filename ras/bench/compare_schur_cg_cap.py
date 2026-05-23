#!/usr/bin/env python3
"""Sweep RAS max_schur_cg_iters with warm-start on a closed-loop replay.

Deterministic Schur CG matvec cap (replaces wall-clock deadline). Use 0 for no cap
beyond cg_max_iter / cg_tol.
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
_OUT_DIR = os.path.join(_REPO, "results", "schur_cg_cap_ablation")

NX, NU, NH, NSIM = 12, 4, 80, 200
SEED = 11
DEFAULT_CAPS = (0, 3, 5, 10, 20, 50, 100, 200)


def run(cmd: list[str], cwd: str | None = None) -> None:
    print("[cmd]", " ".join(cmd))
    if subprocess.run(cmd, cwd=cwd).returncode != 0:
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


def build() -> None:
    os.makedirs(_BUILD, exist_ok=True)
    if not os.path.isfile(os.path.join(_BUILD, "CMakeCache.txt")):
        run(["cmake", "..", "-DCMAKE_BUILD_TYPE=Release"], cwd=_BUILD)
    run(["cmake", "--build", ".", "--target", "ras_benchmark", "-j"], cwd=_BUILD)


def run_case(prob_dir: str, cap: int, out_csv: str) -> None:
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
            "1",
            "--max-schur-cg-iters",
            str(cap),
            "--repeats",
            "1",
            "--eps-abs",
            "1e-3",
            "--max-iter",
            "4000",
            "--cg-max-iter",
            "200",
        ]
    )


def summarize(csv_path: str, cap: int) -> dict:
    df = pd.read_csv(csv_path)
    df = df[df["solver"] == "RAS"]
    return {
        "max_schur_cg_iters": cap,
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
    ap.add_argument("--difficulty", choices=("tight", "loose"), default="tight")
    ap.add_argument("--caps", type=int, nargs="*", default=list(DEFAULT_CAPS))
    ap.add_argument("--skip-build", action="store_true")
    args = ap.parse_args()

    prob_dir = ensure_problem(args.difficulty)
    if not args.skip_build:
        header = os.path.join(_REPO, "ras", "include", "riccati_lti_data.h")
        run(
            [
                sys.executable,
                os.path.join(_REPO, "ras", "scripts", "gen_riccati_lti.py"),
                prob_dir,
                header,
            ]
        )
        build()

    os.makedirs(_OUT_DIR, exist_ok=True)
    tag = f"nx{NX}_nu{NU}_N{NH}_seed{SEED}_{args.difficulty}"
    rows = []
    for cap in args.caps:
        out_csv = os.path.join(_OUT_DIR, f"bench_qp_cap{cap}_{tag}.csv")
        run_case(prob_dir, cap, out_csv)
        rows.append(summarize(out_csv, cap))

    report = {"problem": os.path.basename(prob_dir), "warm_start": 1, "runs": rows}
    out_json = os.path.join(_OUT_DIR, f"summary_{tag}.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2))
    print(f"\nWrote {out_json}")


if __name__ == "__main__":
    main()

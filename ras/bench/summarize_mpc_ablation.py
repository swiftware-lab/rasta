#!/usr/bin/env python3
"""Summarize ras_mpc_ablation CSV: work metrics (deterministic) + time (with IQR).

Verifies that per-step work counters are identical across repeats for each config.
"""

from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

WORK_COLS = [
    "outer_iters",
    "cg_iters_total",
    "cg_faces",
    "cg_cap_faces",
    "cg_iters_last",
    "cg_iter_cap_reached",
    "n_active",
    "converged",
]


def iqr(x: np.ndarray) -> tuple[float, float, float]:
    return float(np.percentile(x, 25)), float(np.median(x)), float(np.percentile(x, 75))


def determinism_report(df: pd.DataFrame) -> dict[str, dict]:
    """For each config, check work columns match across repeats per step."""
    out: dict[str, dict] = {}
    for cfg, g in df.groupby("config"):
        steps = sorted(g["step"].unique())
        reps = sorted(g["repeat"].unique())
        mismatches = 0
        mismatch_steps: list[int] = []
        for step in steps:
            ref = None
            for rep in reps:
                row = g[(g["step"] == step) & (g["repeat"] == rep)].iloc[0]
                sig = tuple(int(row[c]) if c != "cg_tol_last" else float(row[c]) for c in WORK_COLS)
                if ref is None:
                    ref = sig
                elif sig != ref:
                    mismatches += 1
                    if len(mismatch_steps) < 5:
                        mismatch_steps.append(int(step))
                    break
        out[str(cfg)] = {
            "repeats": len(reps),
            "steps": len(steps),
            "work_identical_across_repeats": mismatches == 0,
            "mismatching_steps": mismatches,
            "example_mismatch_steps": mismatch_steps,
        }
    return out


def summarize_config(g: pd.DataFrame) -> dict:
    per_step = g.groupby(["repeat", "step"], as_index=False).first()
    rep_totals = per_step.groupby("repeat").agg(
        sum_cg_iters=("cg_iters_total", "sum"),
        sum_outer=("outer_iters", "sum"),
        sum_cap_faces=("cg_cap_faces", "sum"),
        median_us=("solve_us", "median"),
        p95_us=("solve_us", lambda s: float(np.percentile(s, 95))),
        max_us=("solve_us", "max"),
    )
    return {
        "n_repeats": int(rep_totals.shape[0]),
        "cg_iters_total_per_rollout": {
            "median": float(rep_totals["sum_cg_iters"].median()),
            "min": float(rep_totals["sum_cg_iters"].min()),
            "max": float(rep_totals["sum_cg_iters"].max()),
            "unique_values": sorted(rep_totals["sum_cg_iters"].unique().astype(int).tolist()),
        },
        "outer_iters_per_rollout": {
            "median": float(rep_totals["sum_outer"].median()),
            "unique_values": sorted(rep_totals["sum_outer"].unique().astype(int).tolist()),
        },
        "cg_cap_faces_per_rollout": {
            "median": float(rep_totals["sum_cap_faces"].median()),
            "max": float(rep_totals["sum_cap_faces"].max()),
        },
        "solve_us_per_step": {
            "median_of_rep_medians": float(rep_totals["median_us"].median()),
            "iqr_low": float(np.percentile(rep_totals["median_us"], 25)),
            "iqr_high": float(np.percentile(rep_totals["median_us"], 75)),
            "p95_median": float(rep_totals["p95_us"].median()),
            "max_over_reps": float(rep_totals["max_us"].max()),
        },
        "track_norm_median": float(g["track_norm"].median()),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", help="Per-step log from ras_mpc_ablation")
    ap.add_argument("--json-out", help="Write summary JSON path")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    det = determinism_report(df)

    configs = []
    for cfg, g in df.groupby("config"):
        row = {"config": str(cfg), "determinism": det[str(cfg)], "stats": summarize_config(g)}
        configs.append(row)

    all_deterministic = all(c["determinism"]["work_identical_across_repeats"] for c in configs)

    report = {
        "source_csv": args.csv,
        "all_work_counters_deterministic_across_repeats": all_deterministic,
        "configs": configs,
        "interpretation": (
            "Trust cg_iters_total and outer_iters (should be identical across repeats). "
            "Treat solve_us IQR as host timing noise only."
        ),
    }

    print(json.dumps(report, indent=2))

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nWrote {args.json_out}", file=sys.stderr)

    if not all_deterministic:
        print("\nWARNING: work counters differ across repeats — investigate.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

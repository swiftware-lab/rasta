# RAS benchmark harness

## Solid MPC ablation (preferred)

Use a **single process** that runs every config and repeats in a fixed order. Work counters (`cg_iters_total`, `outer_iters`, …) are **bit-for-bit identical across repeats**; host `solve_us` is reported with IQR only as a rough guide.

```bash
./ras/bench/run_solid_ablation.sh 5
```

Outputs:

- `results/mpc_ablation_solid/steps_r5.csv` — per-step log
- `results/mpc_ablation_solid/summary_r5.json` — determinism check + rollout totals

Manual:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target ras_mpc_ablation -j
./build/ras/ras_mpc_ablation --out results/mpc_ablation_solid/steps.csv --repeats 5
python3 ras/bench/summarize_mpc_ablation.py results/mpc_ablation_solid/steps.csv --json-out results/mpc_ablation_solid/summary.json
```

**How to read the summary**

| Metric | Meaning |
|--------|---------|
| `cg_iters_total_per_rollout` | Sum of Schur CG matvecs over 120 MPC steps (lower is better) |
| `outer_iters_per_rollout` | Active-set outer iterations (algorithm path) |
| `cg_cap_faces_per_rollout` | Faces where `max_schur_cg_iters` truncated CG |
| `solve_us_per_step` | Host wall time; compare IQR across repeats, not single runs |

Configs in `ras_mpc_ablation_main.cpp`: `features_off` (all optional features disabled), `baseline`, `cap5`, `adaptive`, `cap5_adaptive`, and `production_cfg` (uses `ras_solver_config.h` macros).

## Feature toggles (`ras/include/ras_solver_config.h`)

| Macro | Off | On |
|-------|-----|-----|
| `RAS_CFG_WARM_START` | `0` | `1` |
| `RAS_CFG_MAX_SCHUR_CG_ITERS` | `0` | e.g. `5` |
| `RAS_CFG_CG_TOL_ADAPTIVE` | `0` | `1` |

Defaults are **all off**. Teensy firmware enables the recommended stack via `platformio.ini` build flags. Runtime equivalent: set `RiccatiActiveSetSettings` fields after `riccati_active_set_default_settings()`, or call `riccati_active_set_apply_solver_config()`.

`ras_benchmark` CLI: `--warm-start 0|1`, `--max-schur-cg-iters N`, `--cg-tol-adaptive 0|1`.

Exit code 1 from `summarize_mpc_ablation.py` if work counters differ across repeats.

## Legacy scripts (multi-process)

These spawn separate `ras_benchmark` processes per variant; **timing medians can swing between runs** on a loaded desktop. Use them only for quick sweeps; trust **objective gap / iteration counts** when present, not fine-grained `solve_us`.

- `compare_warm_start.py` — cold vs warm working set
- `compare_schur_cg_cap.py` — `max_schur_cg_iters` sweep
- `compare_adaptive_cg_tol.py` — adaptive CG tolerance (superseded for reporting by solid ablation)

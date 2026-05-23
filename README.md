# cps-compiler

TODO:
- Box-constraint Schur specialization (no full nz zeroing)

Done:
- Working-set warm start (`warm_start`, prune + λ warm-start)
- Deterministic Schur CG matvec cap (`max_schur_cg_iters`, `cg_iter_cap_reached`)
- Adaptive Schur CG rtol (`cg_tol_adaptive`, loose-after-add + outer ramp)

Each optional feature defaults **off** in `riccati_active_set_default_settings()`. Enable via `ras/include/ras_solver_config.h` (compile-time), `riccati_active_set_apply_solver_config()`, or runtime `RiccatiActiveSetSettings` fields. Teensy uses `-DRAS_CFG_*` in `ras/teensy_platformio/platformio.ini` (warm + cap5 + adaptive).

Potential items:
- Multi-constraint pivoting per outer iteration
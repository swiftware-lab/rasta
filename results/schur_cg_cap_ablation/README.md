# RAS Schur CG matvec cap ablation

Deterministic safety rail: `max_schur_cg_iters` limits Schur CG iterations (one Riccati
matvec per iteration). `0` disables the cap (only `cg_max_iter` and `cg_tol` apply).

```bash
python3 ras/bench/compare_schur_cg_cap.py --difficulty tight
```

Map iteration count to wall time offline by profiling one matvec on the target MCU,
then set `max_schur_cg_iters` for the Crazyflie / Teensy build.

Status flag: `cg_iter_cap_reached` on `RiccatiActiveSetStatus`.

# cps-compiler

TODO:
- Box-constraint Schur specialization (no full nz zeroing)
- Adaptive Schur CG tolerance across outer AS steps

Done:
- Working-set warm start (`warm_start`, prune + λ warm-start)
- Deterministic Schur CG matvec cap (`max_schur_cg_iters`, `cg_iter_cap_reached`)

Potential items:
- Multi-constraint pivoting per outer iteration
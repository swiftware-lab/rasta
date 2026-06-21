#ifndef RAS_SOLVER_CONFIG_H
#define RAS_SOLVER_CONFIG_H

/**
 * Compile-time toggles for optional RAS solver features.
 *
 * Each feature is OFF when its macro is 0 (default). Set to 1 or a positive
 * integer via this header or -DRAS_CFG_* on the compiler command line.
 *
 * After riccati_active_set_default_settings(), call
 * riccati_active_set_apply_solver_config() to copy these into
 * RiccatiActiveSetSettings, or set the same fields at runtime.
 */

/** Working-set + Schur λ warm-start across MPC steps. 0 = cold start each solve. */
#ifndef RAS_CFG_WARM_START
#define RAS_CFG_WARM_START 0
#endif

/**
 * Schur CG matvec cap per face (deterministic). 0 = use cg_max_iter only.
 * Positive values enable the cap (e.g. 5 for offline-tuned embedded budget).
 */
#ifndef RAS_CFG_MAX_SCHUR_CG_ITERS
#define RAS_CFG_MAX_SCHUR_CG_ITERS 0
#endif

/** Adaptive Schur CG rtol across outer AS steps. 0 = fixed cg_tol only. */
#ifndef RAS_CFG_CG_TOL_ADAPTIVE
#define RAS_CFG_CG_TOL_ADAPTIVE 0
#endif

/** Used only when RAS_CFG_CG_TOL_ADAPTIVE is nonzero. */
#ifndef RAS_CFG_CG_TOL_LOOSE
#define RAS_CFG_CG_TOL_LOOSE 1e-2f
#endif

/** Final adaptive rtol; 0 means use RiccatiActiveSetSettings::cg_tol. */
#ifndef RAS_CFG_CG_TOL_TIGHT
#define RAS_CFG_CG_TOL_TIGHT 0.0f
#endif

#ifndef RAS_CFG_CG_TOL_RAMP_OUTER_ITERS
#define RAS_CFG_CG_TOL_RAMP_OUTER_ITERS 5
#endif

#endif /* RAS_SOLVER_CONFIG_H */

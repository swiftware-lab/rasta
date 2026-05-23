#ifndef RICCATI_ACTIVE_SET_H
#define RICCATI_ACTIVE_SET_H

#ifdef __cplusplus
extern "C" {
#endif

#include "riccati_lti.h"

#ifndef RICCATI_MAX_ACTIVE
#define RICCATI_MAX_ACTIVE 150
#endif

#define RICCATI_NZ   ((RICCATI_NH + 1) * RICCATI_NX + RICCATI_NH * RICCATI_NU)
#define RICCATI_NEQ  ((RICCATI_NH + 1) * RICCATI_NX)
#define RICCATI_NINEQ (2 * RICCATI_NZ)

typedef struct {
    RiccatiWorkspace riccati_ws;
    int active_set[RICCATI_MAX_ACTIVE];
    int is_active[RICCATI_NINEQ];
    int n_active;
    float primal[RICCATI_NZ];
    float dual_eq[RICCATI_NEQ];
    float dual_ineq[RICCATI_NINEQ];
    float cg_r[RICCATI_MAX_ACTIVE];
    float cg_p[RICCATI_MAX_ACTIVE];
    float cg_Ap[RICCATI_MAX_ACTIVE];
    float lambda_act[RICCATI_MAX_ACTIVE];
    float tmp_n[RICCATI_NZ];
    float z_base[RICCATI_NZ];
    float Cx_cache[RICCATI_NINEQ];
    float d_bound[RICCATI_NINEQ];
    float rhs_act[RICCATI_MAX_ACTIVE];
    float b_dyn[RICCATI_NEQ];
    /* Warm-start cache (previous MPC step). */
    int warm_n_active;
    int warm_active_set[RICCATI_MAX_ACTIVE];
    float warm_lambda[RICCATI_MAX_ACTIVE];
    int warm_has_state;
#ifdef RAS_BENCH_WARM_SNAPSHOT
    /* Benchmark-only: isolate timing repeats within one MPC step. */
    int warm_snap_n_active;
    int warm_snap_active_set[RICCATI_MAX_ACTIVE];
    float warm_snap_lambda[RICCATI_MAX_ACTIVE];
#endif
} RiccatiActiveSetWorkspace;

typedef struct {
    float eps_abs;
    int max_iter;
    int cg_max_iter;
    float cg_tol;
    int warm_start;
    /**
     * Deterministic Schur CG matvec cap (one matvec per iteration).
     * 0 = use cg_max_iter only; otherwise min(cg_max_iter, max_schur_cg_iters).
     */
    int max_schur_cg_iters;
} RiccatiActiveSetSettings;

typedef struct {
    int converged;
    int iterations;
    int n_active;
    float eq_violation;
    float ineq_violation;
    /** CG iterations in the last face solve (0 if |W|=0). */
    int cg_iters_last;
    /** Set if any face solve in this call hit max_schur_cg_iters before cg_tol. */
    int cg_iter_cap_reached;
} RiccatiActiveSetStatus;

void riccati_active_set_solve(
    const float *x0,
    const float *xref,
    const float *uref,
    float *u_out,
    float *x_out,
    RiccatiActiveSetWorkspace *ws,
    const RiccatiActiveSetSettings *settings,
    RiccatiActiveSetStatus *status
);

void riccati_active_set_default_settings(RiccatiActiveSetSettings *s);

/** Save working set and multipliers (for benchmark timing repeats). */
void riccati_active_set_warm_snapshot(RiccatiActiveSetWorkspace *ws);

/** Restore a snapshot taken by riccati_active_set_warm_snapshot. */
void riccati_active_set_warm_restore(RiccatiActiveSetWorkspace *ws);

#ifdef __cplusplus
}
#endif

#endif

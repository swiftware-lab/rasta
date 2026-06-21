#include "riccati_active_set.h"
#include "ras_solver_config.h"
#include "riccati_lti.h"
#include <Eigen/Dense>
#include <string.h>
#include <math.h>

using namespace Eigen;

#define NX   RICCATI_NX
#define NU   RICCATI_NU
#define NH   RICCATI_NH
#define NZ   RICCATI_NZ
#define NEQ  RICCATI_NEQ
#define NINEQ RICCATI_NINEQ
#define N_X  ((NH + 1) * NX)
#define N_U  (NH * NU)

#define ZERO_TOL 1e-14f

static int last_add_iter[RICCATI_NINEQ];
static int last_drop_iter[RICCATI_NINEQ];
static int global_iter = 1000;

static const Map<const Matrix<float, NX, NX, RowMajor>> A_map(riccati_A);
static const Map<const Matrix<float, NX, NU, RowMajor>> B_map(riccati_B);

static inline void decode_constraint(int c, int &var, float &sign) {
    if (c < N_X) { var = c; sign = 1.0f; }
    else if (c < 2 * N_X) { var = c - N_X; sign = -1.0f; }
    else if (c < 2 * N_X + N_U) { var = N_X + (c - 2 * N_X); sign = 1.0f; }
    else { var = N_X + (c - 2 * N_X - N_U); sign = -1.0f; }
}

static void get_d(float *d) {
    for (int i = 0; i < N_X; ++i) {
        d[i] = riccati_xmax[i % NX];
        d[N_X + i] = -riccati_xmin[i % NX];
    }
    for (int i = 0; i < N_U; ++i) {
        d[2 * N_X + i] = riccati_umax[i % NU];
        d[2 * N_X + N_U + i] = -riccati_umin[i % NU];
    }
}

static void C_active_mult(const int *active_set, int n_active, const float *z, float *y) {
    for (int a = 0; a < n_active; ++a) {
        int var; float sign;
        decode_constraint(active_set[a], var, sign);
        y[a] = sign * z[var];
    }
}

static void CT_active_mult(const int *active_set, int n_active, const float *v, float *rhs_z) {
    Map<VectorXf>(rhs_z, NZ).setZero();
    for (int a = 0; a < n_active; ++a) {
        int var; float sign;
        decode_constraint(active_set[a], var, sign);
        rhs_z[var] += sign * v[a];
    }
}

static void schur_matvec_riccati(const int *active_set, int n_active,
                                 const float *v, float *out,
                                 RiccatiWorkspace *ws, float *q_buf, float *z_out) {
    CT_active_mult(active_set, n_active, v, q_buf);
    Map<VectorXf> q(q_buf, NZ);
    q = -q;
    riccati_lti_solve_linear(NULL, q_buf, q_buf + N_X,
                            z_out + N_X, z_out, ws);
    C_active_mult(active_set, n_active, z_out, out);
}

static void dynamics_residual(const float *z, float *out) {
    typedef Matrix<float, NX, 1> VecNx;
    typedef Matrix<float, NU, 1> VecNu;
    const float *x = z;
    const float *u = z + N_X;

    Map<VecNx> out_0(out);
    out_0 = -Map<const VecNx>(x);
    for (int k = 1; k <= NH; ++k) {
        Map<VecNx> out_k(out + k * NX);
        Map<const VecNx> xkm1(x + (k - 1) * NX);
        Map<const VecNu> ukm1(u + (k - 1) * NU);
        Map<const VecNx> xk(x + k * NX);
        out_k.noalias() = A_map * xkm1 + B_map * ukm1 - xk;
    }
}

void riccati_active_set_default_settings(RiccatiActiveSetSettings *s) {
    s->eps_abs = 1e-4f;
    s->max_iter = 100;
    s->cg_max_iter = 200;
    s->cg_tol = 1e-4f;
    s->warm_start = 0;
    s->max_schur_cg_iters = 0;
    s->cg_tol_adaptive = 0;
    s->cg_tol_loose = 1e-2f;
    s->cg_tol_tight = 0.0f;
    s->cg_tol_ramp_outer_iters = 5;
}

void riccati_active_set_apply_solver_config(RiccatiActiveSetSettings *s) {
    s->warm_start = RAS_CFG_WARM_START ? 1 : 0;
    s->max_schur_cg_iters = RAS_CFG_MAX_SCHUR_CG_ITERS;
    s->cg_tol_adaptive = RAS_CFG_CG_TOL_ADAPTIVE ? 1 : 0;
    s->cg_tol_loose = RAS_CFG_CG_TOL_LOOSE;
    s->cg_tol_tight = RAS_CFG_CG_TOL_TIGHT;
    s->cg_tol_ramp_outer_iters = RAS_CFG_CG_TOL_RAMP_OUTER_ITERS;
}

static float schur_cg_tol_tight(const RiccatiActiveSetSettings *settings) {
    if (settings->cg_tol_tight > 0.0f)
        return settings->cg_tol_tight;
    return settings->cg_tol;
}

static float schur_cg_tol_ramp(const RiccatiActiveSetSettings *settings, int outer_iter) {
    const float loose = settings->cg_tol_loose;
    const float tight = schur_cg_tol_tight(settings);
    const int ramp = settings->cg_tol_ramp_outer_iters;
    if (ramp <= 0)
        return tight;
    float u = (float)outer_iter / (float)ramp;
    if (u >= 1.0f)
        return tight;
    if (u <= 0.0f)
        return loose;
    const float log_loose = log10f(loose > 0.0f ? loose : 1e-12f);
    const float log_tight = log10f(tight > 0.0f ? tight : 1e-12f);
    return powf(10.0f, log_loose + u * (log_tight - log_loose));
}

static float schur_cg_tol_eff(const RiccatiActiveSetSettings *settings, int outer_iter,
                              int loose_after_add) {
    if (!settings->cg_tol_adaptive)
        return settings->cg_tol;
    if (loose_after_add)
        return settings->cg_tol_loose;
    return schur_cg_tol_ramp(settings, outer_iter);
}

static int schur_cg_iter_limit(const RiccatiActiveSetSettings *settings) {
    int lim = settings->cg_max_iter;
    if (settings->max_schur_cg_iters > 0 && settings->max_schur_cg_iters < lim)
        lim = settings->max_schur_cg_iters;
    return lim;
}

static int active_set_equal(const int *a, const int *b, int n) {
    for (int i = 0; i < n; ++i)
        if (a[i] != b[i]) return 0;
    return 1;
}

/** Drop warmed constraints that are not on the boundary for the current z_base. */
static void prune_warm_working_set(RiccatiActiveSetWorkspace *ws, const float *z,
                                  const float *d, float tol) {
    if (ws->n_active == 0) return;
    int write = 0;
    for (int a = 0; a < ws->n_active; ++a) {
        int c = ws->active_set[a];
        int var;
        float sign;
        decode_constraint(c, var, sign);
        const float viol = sign * z[var] - d[c];
        if (viol >= -tol) {
            ws->active_set[write++] = c;
        } else {
            ws->is_active[c] = 0;
        }
    }
    if (write != ws->n_active) {
        ws->n_active = write;
        ws->warm_has_state = 0;
    }
}

void riccati_active_set_warm_snapshot(RiccatiActiveSetWorkspace *ws) {
#ifdef RAS_BENCH_WARM_SNAPSHOT
    ws->warm_snap_n_active = ws->n_active;
    if (ws->n_active > 0) {
        memcpy(ws->warm_snap_active_set, ws->active_set,
               (size_t)ws->n_active * sizeof(int));
        memcpy(ws->warm_snap_lambda, ws->lambda_act,
               (size_t)ws->n_active * sizeof(float));
    }
#else
    (void)ws;
#endif
}

void riccati_active_set_warm_restore(RiccatiActiveSetWorkspace *ws) {
#ifdef RAS_BENCH_WARM_SNAPSHOT
    ws->n_active = ws->warm_snap_n_active;
    memset(ws->is_active, 0, NINEQ * sizeof(int));
    for (int a = 0; a < ws->n_active; ++a) {
        int c = ws->warm_snap_active_set[a];
        ws->is_active[c] = 1;
    }
    if (ws->n_active > 0) {
        memcpy(ws->active_set, ws->warm_snap_active_set,
               (size_t)ws->n_active * sizeof(int));
        memcpy(ws->lambda_act, ws->warm_snap_lambda,
               (size_t)ws->n_active * sizeof(float));
    }
#else
    (void)ws;
#endif
}

void riccati_active_set_solve(
    const float *x0,
    const float *xref,
    const float *uref,
    float *u_out,
    float *x_out,
    RiccatiActiveSetWorkspace *ws,
    const RiccatiActiveSetSettings *settings,
    RiccatiActiveSetStatus *status
) {
    float *d = ws->d_bound;
    get_d(d);

    if (!settings->warm_start) {
        memset(ws->is_active, 0, NINEQ * sizeof(int));
        ws->n_active = 0;
        ws->warm_has_state = 0;
    }
    status->iterations = 0;
    status->converged = 0;
    status->cg_iters_last = 0;
    status->cg_iter_cap_reached = 0;
    status->cg_tol_last = 0.0f;
    status->cg_iters_total = 0;
    status->cg_faces = 0;
    status->cg_cap_faces = 0;

    int loose_next_face = 0;

    const float add_tol = settings->eps_abs;
    const float drop_tol = settings->eps_abs;

    float *q_buf = ws->tmp_n;

    riccati_lti_solve(x0, xref, uref, u_out, x_out, &ws->riccati_ws);
    Map<VectorXf> z_base(ws->z_base, NZ);
    Map<VectorXf> primal(ws->primal, NZ);
    for (int k = 0; k <= NH; ++k)
        memcpy(ws->z_base + k * NX, x_out + k * NX, NX * sizeof(float));
    memcpy(ws->z_base + N_X, u_out, N_U * sizeof(float));

    if (settings->warm_start && ws->n_active > 0)
        prune_warm_working_set(ws, ws->z_base, d, add_tol);

    while (status->iterations < settings->max_iter) {
        int n_active = ws->n_active;
        const int *active_set = ws->active_set;

        if (n_active == 0) {
            status->cg_iters_last = 0;
            primal = z_base;
            Map<VectorXf>(ws->dual_ineq, NINEQ).setZero();
        } else {
            float *rhs_act = ws->rhs_act;
            for (int a = 0; a < n_active; ++a)
                rhs_act[a] = d[active_set[a]];
            C_active_mult(active_set, n_active, ws->z_base, ws->cg_Ap);
            for (int a = 0; a < n_active; ++a)
                rhs_act[a] -= ws->cg_Ap[a];

            Map<VectorXf> lambda(ws->lambda_act, n_active);
            Map<VectorXf> r(ws->cg_r, n_active);
            Map<VectorXf> p_cg(ws->cg_p, n_active);
            Map<VectorXf> Ap(ws->cg_Ap, n_active);
            Map<VectorXf> rhs_v(rhs_act, n_active);

            int cg_warm = 0;
            if (settings->warm_start && ws->warm_has_state &&
                ws->warm_n_active == n_active &&
                active_set_equal(ws->warm_active_set, active_set, n_active)) {
                memcpy(ws->lambda_act, ws->warm_lambda,
                       (size_t)n_active * sizeof(float));
                cg_warm = 1;
            } else {
                lambda.setZero();
            }
            if (cg_warm) {
                schur_matvec_riccati(active_set, n_active, ws->lambda_act, ws->cg_Ap,
                                    &ws->riccati_ws, q_buf, ws->tmp_n);
                r = rhs_v - Ap;
            } else {
                r = rhs_v;
            }
            p_cg = r;
            float rsold = r.squaredNorm();
            if (fabsf(rsold) < 1e-30f) rsold = 0.0f;
            float rhs_norm = sqrtf(rsold);
            if (rhs_norm < ZERO_TOL) rhs_norm = 1.0f;

            const float cg_tol_eff =
                schur_cg_tol_eff(settings, status->iterations, loose_next_face);
            loose_next_face = 0;
            status->cg_tol_last = cg_tol_eff;

            const int cg_limit = schur_cg_iter_limit(settings);
            int cg_done = 0;
            int cg_tol_met = 0;
            for (int cg_iter = 0; cg_iter < cg_limit; ++cg_iter) {
                schur_matvec_riccati(active_set, n_active, ws->cg_p, ws->cg_Ap,
                                    &ws->riccati_ws, q_buf, ws->tmp_n);
                cg_done++;
                Ap += 1e-8f * p_cg;
                float pAp = p_cg.dot(Ap);
                if (fabsf(pAp) < 1e-30f) pAp = 0.0f;
                if (pAp <= 1e-12f) break;
                float alpha = rsold / pAp;
                lambda += alpha * p_cg;
                r -= alpha * Ap;
                float rsnew = r.squaredNorm();
                if (fabsf(rsnew) < 1e-30f) rsnew = 0.0f;
                if (rsnew <= 0.0f) break;
                if (sqrtf(rsnew) / rhs_norm < cg_tol_eff) {
                    cg_tol_met = 1;
                    break;
                }
                float beta = rsnew / (rsold + ZERO_TOL);
                p_cg = r + beta * p_cg;
                rsold = rsnew;
            }
            status->cg_iters_last = cg_done;
            status->cg_iters_total += cg_done;
            status->cg_faces++;
            if (!cg_tol_met && settings->max_schur_cg_iters > 0 &&
                cg_done >= settings->max_schur_cg_iters) {
                status->cg_iter_cap_reached = 1;
                status->cg_cap_faces++;
            }

            CT_active_mult(active_set, n_active, ws->lambda_act, q_buf);
            Map<VectorXf>(q_buf, NZ) = -Map<VectorXf>(q_buf, NZ);
            Map<VectorXf> tmp(ws->tmp_n, NZ);
            riccati_lti_solve_linear(NULL, q_buf, q_buf + N_X,
                                    ws->tmp_n + N_X, ws->tmp_n, &ws->riccati_ws);
            primal = z_base + tmp;

            Map<VectorXf>(ws->dual_ineq, NINEQ).setZero();
            for (int a = 0; a < n_active; ++a)
                ws->dual_ineq[active_set[a]] = -ws->lambda_act[a];
        }

        for (int k = 0; k <= NH; ++k)
            memcpy(x_out + k * NX, ws->primal + k * NX, NX * sizeof(float));
        memcpy(u_out, ws->primal + N_X, N_U * sizeof(float));

        for (int i = 0; i < NINEQ; ++i) {
            int var; float sign;
            decode_constraint(i, var, sign);
            ws->Cx_cache[i] = sign * ws->primal[var];
        }

        int add_idx = -1;
        float max_viol = 0.0f;
        for (int i = 0; i < NINEQ; ++i) {
            if (ws->is_active[i]) continue;
            if (global_iter - last_drop_iter[i] < 3) continue;
            float viol = ws->Cx_cache[i] - d[i];
            if (viol > max_viol + add_tol) { max_viol = viol; add_idx = i; }
        }

        if (add_idx < 0) {
            int drop_idx = -1;
            float min_dual = 0.0f;
            for (int a = 0; a < n_active; ++a) {
                int c = active_set[a];
                if (global_iter - last_add_iter[c] < 3) continue;
                if (ws->dual_ineq[c] < min_dual - drop_tol) {
                    min_dual = ws->dual_ineq[c];
                    drop_idx = c;
                }
            }
            if (drop_idx < 0) {
                status->converged = 1;
                break;
            }
            loose_next_face = 0;
            ws->is_active[drop_idx] = 0;
            last_drop_iter[drop_idx] = global_iter;
            int found = -1;
            for (int a = 0; a < n_active; ++a) {
                if (active_set[a] == drop_idx) { found = a; break; }
            }
            if (found >= 0) {
                for (int aa = found; aa < n_active - 1; ++aa)
                    ws->active_set[aa] = ws->active_set[aa + 1];
                ws->n_active--;
            }
        } else {
            if (ws->n_active >= RICCATI_MAX_ACTIVE) {
                int drop_for_room = -1;
                float min_dual = 0.0f;
                for (int a = 0; a < n_active; ++a) {
                    int c = active_set[a];
                    if (ws->dual_ineq[c] < min_dual - drop_tol) {
                        min_dual = ws->dual_ineq[c];
                        drop_for_room = c;
                    }
                }
                if (drop_for_room < 0) {
                    status->converged = 0;
                    break;
                }
                ws->is_active[drop_for_room] = 0;
                last_drop_iter[drop_for_room] = global_iter;
                int found = -1;
                for (int a = 0; a < n_active; ++a) {
                    if (active_set[a] == drop_for_room) {
                        found = a;
                        break;
                    }
                }
                if (found >= 0) {
                    for (int aa = found; aa < n_active - 1; ++aa)
                        ws->active_set[aa] = ws->active_set[aa + 1];
                    ws->n_active--;
                }
                ws->warm_has_state = 0;
            } else {
            ws->is_active[add_idx] = 1;
            ws->active_set[ws->n_active] = add_idx;
            last_add_iter[add_idx] = global_iter;
            ws->n_active++;
            if (settings->cg_tol_adaptive)
                loose_next_face = 1;
            }
        }
        global_iter++;
        if (global_iter > 1000000000) {
            memset(last_add_iter, 0, sizeof(last_add_iter));
            memset(last_drop_iter, 0, sizeof(last_drop_iter));
            global_iter = 1000;
        }
        status->iterations++;
    }

    status->n_active = ws->n_active;

    if (settings->warm_start) {
        ws->warm_n_active = ws->n_active;
        ws->warm_has_state = 1;
        if (ws->n_active > 0) {
            memcpy(ws->warm_active_set, ws->active_set,
                   (size_t)ws->n_active * sizeof(int));
            memcpy(ws->warm_lambda, ws->lambda_act,
                   (size_t)ws->n_active * sizeof(float));
        }
    }

    float *b = ws->b_dyn;
    for (int i = 0; i < NX; ++i) b[i] = -x0[i];
    for (int i = NX; i < NEQ; ++i) b[i] = 0.0f;
    dynamics_residual(ws->primal, ws->tmp_n);
    status->eq_violation = 0.0f;
    for (int i = 0; i < NEQ; ++i) {
        float v = fabsf(ws->tmp_n[i] - b[i]);
        if (v > status->eq_violation) status->eq_violation = v;
    }
    status->ineq_violation = 0.0f;
    for (int i = 0; i < NINEQ; ++i) {
        float v = ws->Cx_cache[i] - d[i];
        if (v > status->ineq_violation) status->ineq_violation = v;
    }
}

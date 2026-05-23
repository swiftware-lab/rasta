/**
 * Single-process MPC ablation for RAS: deterministic work counters + timing.
 *
 * Runs all configs in one process (same cache warmth order), repeats each config,
 * logs per-step CSV. Use ras/bench/summarize_mpc_ablation.py for aggregates and
 * determinism checks.
 */
#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#include <Eigen/Dense>

#include "ras_solver_config.h"
#include "riccati_active_set.h"

using namespace Eigen;

typedef Matrix<float, RICCATI_NX, 1> VecNx;
typedef Matrix<float, RICCATI_NU, 1> VecNu;
typedef Map<const Matrix<float, RICCATI_NX, RICCATI_NX, RowMajor>> MapA;
typedef Map<const Matrix<float, RICCATI_NX, RICCATI_NU, RowMajor>> MapB;

static const MapA A_dyn(riccati_A);
static const MapB B_dyn(riccati_B);

struct AblationConfig {
    const char *name;
    int warm_start;
    int max_schur_cg_iters;
    int cg_tol_adaptive;
    float cg_tol_loose;
    float cg_tol_tight;
    int cg_tol_ramp_outer_iters;
};

static const AblationConfig kConfigs[] = {
    {"features_off", 0, 0, 0, 1e-2f, 0.0f, 5},
    {"baseline", 1, 0, 0, 1e-2f, 0.0f, 5},
    {"cap5", 1, 5, 0, 1e-2f, 0.0f, 5},
    {"adaptive", 1, 0, 1, 1e-2f, 0.0f, 5},
    {"cap5_adaptive", 1, 5, 1, 1e-2f, 0.0f, 5},
    {"production_cfg", -1, -1, -1, 0.0f, 0.0f, 0},
};

static void apply_config(RiccatiActiveSetSettings *s, const AblationConfig &c) {
    riccati_active_set_default_settings(s);
    s->eps_abs = 1e-3f;
    s->max_iter = 4000;
    s->cg_max_iter = 200;
    s->cg_tol = 1e-4f;
    if (c.warm_start < 0) {
        riccati_active_set_apply_solver_config(s);
    } else {
        s->warm_start = c.warm_start;
        s->max_schur_cg_iters = c.max_schur_cg_iters;
        s->cg_tol_adaptive = c.cg_tol_adaptive;
        s->cg_tol_loose = c.cg_tol_loose;
        s->cg_tol_tight = c.cg_tol_tight;
        s->cg_tol_ramp_outer_iters = c.cg_tol_ramp_outer_iters;
    }
}

static void rollout(const AblationConfig &cfg, int repeat, FILE *out) {
    RiccatiActiveSetWorkspace ws{};
    RiccatiActiveSetSettings settings{};
    RiccatiActiveSetStatus status{};
    apply_config(&settings, cfg);

    float x_state[RICCATI_NX];
    for (int i = 0; i < RICCATI_NX; ++i)
        x_state[i] = riccati_Xref[i];

    float u_out[RICCATI_NH * RICCATI_NU];
    float x_out[(RICCATI_NH + 1) * RICCATI_NX];

    const int n_steps = RICCATI_NSIM - RICCATI_NH;

    for (int step = 0; step < n_steps; ++step) {
        const float *xref = &riccati_Xref[step * RICCATI_NX];

        const auto t0 = std::chrono::steady_clock::now();
        riccati_active_set_solve(x_state, xref, nullptr, u_out, x_out, &ws, &settings,
                                 &status);
        const auto t1 = std::chrono::steady_clock::now();
        const double solve_us =
            std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count() / 1000.0;

        float track_norm = 0.0f;
        for (int i = 0; i < RICCATI_NX; ++i) {
            const float e = x_state[i] - xref[i];
            track_norm += e * e;
        }
        track_norm = sqrtf(track_norm);

        std::fprintf(out,
                       "%s,%d,%d,%.3f,%d,%d,%d,%d,%d,%d,%.9e,%d,%d,%.6f\n",
                       cfg.name, repeat, step, solve_us, status.iterations,
                       status.cg_iters_total, status.cg_faces, status.cg_cap_faces,
                       status.cg_iters_last, status.cg_iter_cap_reached,
                       status.cg_tol_last, status.n_active, status.converged,
                       static_cast<double>(track_norm));

        if (status.converged) {
            Map<VecNx> xn(x_state);
            Map<const VecNu> u0(u_out);
            xn.noalias() = A_dyn * Map<const VecNx>(x_state) + B_dyn * u0;
        }
    }
}

static void usage(const char *argv0) {
    std::fprintf(stderr,
                 "Usage: %s [--out PATH] [--repeats N]\n"
                 "  Writes per-step CSV (default stdout).\n",
                 argv0);
}

int main(int argc, char **argv) {
    const char *out_path = nullptr;
    int repeats = 5;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_path = argv[++i];
        } else if (std::strcmp(argv[i], "--repeats") == 0 && i + 1 < argc) {
            repeats = std::atoi(argv[++i]);
            if (repeats < 1) repeats = 1;
        } else {
            usage(argv[0]);
            return 2;
        }
    }

    FILE *out = stdout;
    if (out_path) {
        out = std::fopen(out_path, "w");
        if (!out) {
            std::perror(out_path);
            return 1;
        }
    }

    std::fprintf(out,
                 "config,repeat,step,solve_us,outer_iters,cg_iters_total,cg_faces,"
                 "cg_cap_faces,cg_iters_last,cg_iter_cap_reached,cg_tol_last,"
                 "n_active,converged,track_norm\n");

    for (const AblationConfig &cfg : kConfigs) {
        for (int r = 0; r < repeats; ++r) {
            rollout(cfg, r, out);
        }
    }

    if (out_path)
        std::fclose(out);

    std::fprintf(stderr,
                 "ras_mpc_ablation: %zu configs x %d repeats x %d steps\n",
                 sizeof(kConfigs) / sizeof(kConfigs[0]), repeats,
                 RICCATI_NSIM - RICCATI_NH);
    return 0;
}

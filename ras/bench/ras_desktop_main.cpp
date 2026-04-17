#include <chrono>
#include <cstdio>
#include <cstring>
#include <cstdlib>

#include <Eigen/Dense>

#include "riccati_active_set.h"

using namespace Eigen;

static void add_noise(float x[], int n) {
    for (int i = 0; i < n; ++i) {
        float noise = ((float)rand() / (float)RAND_MAX - 0.5f) * 2.0f * 0.01f;
        x[i] += noise;
    }
}

typedef Matrix<float, RICCATI_NX, 1> VecNx;
typedef Matrix<float, RICCATI_NU, 1> VecNu;
typedef Map<const Matrix<float, RICCATI_NX, RICCATI_NX, RowMajor>> MapA;
typedef Map<const Matrix<float, RICCATI_NX, RICCATI_NU, RowMajor>> MapB;

static const MapA A_dyn(riccati_A);
static const MapB B_dyn(riccati_B);

static void system_dynamics(float xn[], const float x[], const float u[]) {
    Map<VecNx> xn_map(xn);
    xn_map.noalias() = A_dyn * Map<const VecNx>(x) + B_dyn * Map<const VecNu>(u);
}

static float compute_norm(const float x[], const float xref[]) {
    return (Map<const VecNx>(x) - Map<const VecNx>(xref)).norm();
}

int main() {
    std::srand(123);

    RiccatiActiveSetWorkspace as_ws{};
    RiccatiActiveSetSettings as_settings{};
    RiccatiActiveSetStatus as_status{};

    float x_state[RICCATI_NX] = {0};
    float xn_state[RICCATI_NX] = {0};
    float u_out[RICCATI_NH * RICCATI_NU] = {0};
    float x_out[(RICCATI_NH + 1) * RICCATI_NX] = {0};

    riccati_active_set_default_settings(&as_settings);
    as_settings.max_iter = 300;

    std::puts("Start");

    for (int step = 0; step < RICCATI_NSIM - RICCATI_NH; step++) {
        const float *xref = &riccati_Xref[step * RICCATI_NX];

        const auto t0 = std::chrono::steady_clock::now();
        riccati_active_set_solve(x_state, xref, NULL, u_out, x_out, &as_ws, &as_settings, &as_status);
        const auto t1 = std::chrono::steady_clock::now();
        const auto us = std::chrono::duration_cast<std::chrono::microseconds>(t1 - t0).count();

        const float norm = compute_norm(x_state, xref);

        if (as_status.converged == 1) {
            system_dynamics(xn_state, x_state, u_out);
            add_noise(xn_state, RICCATI_NX);
            std::memcpy(x_state, xn_state, RICCATI_NX * sizeof(float));
        } else {
            std::puts("WARN: Solver did not converge, skipping dynamics update");
        }

        std::printf("%10.4f %10d %10ld\n", static_cast<double>(norm), as_status.iterations, static_cast<long>(us));
    }

    std::printf("solver_workspace=%zu\n", sizeof(RiccatiActiveSetWorkspace));
    return 0;
}

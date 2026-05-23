#include <Arduino.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

#include "riccati_active_set.h"
#include "memory_util.h"
#include <Eigen/Dense>

using namespace Eigen;

#ifndef LED_BUILTIN
#define LED_BUILTIN 13
#endif

static RiccatiActiveSetWorkspace as_ws;
static RiccatiActiveSetSettings as_settings;
static RiccatiActiveSetStatus as_status;

static float x_state[RICCATI_NX] = {0};
static float xn_state[RICCATI_NX] = {0};
static float u_out[RICCATI_NH * RICCATI_NU] = {0};
static float x_out[(RICCATI_NH + 1) * RICCATI_NX] = {0};

typedef Matrix<float, RICCATI_NX, 1> VecNx;
typedef Matrix<float, RICCATI_NU, 1> VecNu;
typedef Map<const Matrix<float, RICCATI_NX, RICCATI_NX, RowMajor>> MapA;
typedef Map<const Matrix<float, RICCATI_NX, RICCATI_NU, RowMajor>> MapB;

static const MapA A_dyn(riccati_A);
static const MapB B_dyn(riccati_B);

static void add_noise(float x[], int n) {
    for (int i = 0; i < n; ++i) {
        float noise = ((float)rand() / RAND_MAX - 0.5f) * 2.0f * 0.01f;
        x[i] += noise;
    }
}

static void system_dynamics(float xn[], const float x[], const float u[]) {
    Map<VecNx> xn_map(xn);
    xn_map.noalias() = A_dyn * Map<const VecNx>(x) + B_dyn * Map<const VecNu>(u);
}

static float compute_norm(const float x[], const float xref[]) {
    return (Map<const VecNx>(x) - Map<const VecNx>(xref)).norm();
}

void setup() {
    uint32_t fpscr;
    __asm__ __volatile__("vmrs %0, fpscr" : "=r"(fpscr));
    fpscr |= (1UL << 24);
    __asm__ __volatile__("vmsr fpscr, %0" : : "r"(fpscr));

    srand(123);
    pinMode(LED_BUILTIN, OUTPUT);

    Serial.begin(9600);
    while (!Serial) { continue; }

    riccati_active_set_default_settings(&as_settings);
    as_settings.warm_start = 1;
    as_settings.max_iter = 300;
    /* Schur CG matvec cap (0 = off). Set from offline profiling on target MCU. */
    as_settings.max_schur_cg_iters = 0;

    Serial.print("Xref[0:4]=");
    Serial.print(riccati_Xref[0], 4);
    Serial.print(" ");
    Serial.print(riccati_Xref[1], 4);
    Serial.print(" ");
    Serial.print(riccati_Xref[2], 4);
    Serial.print(" ");
    Serial.print(riccati_Xref[3], 4);
    Serial.print("  Xref[132:136]=");
    Serial.print(riccati_Xref[132], 4);
    Serial.print(" ");
    Serial.print(riccati_Xref[133], 4);
    Serial.print(" ");
    Serial.print(riccati_Xref[134], 4);
    Serial.print(" ");
    Serial.println(riccati_Xref[135], 4);

    Serial.println("Start");

    for (int step = 0; step < RICCATI_NSIM - RICCATI_NH; step++) {
        const float *xref = &riccati_Xref[step * RICCATI_NX];

        unsigned long start = micros();
        riccati_active_set_solve(x_state, xref, NULL, u_out, x_out, &as_ws, &as_settings, &as_status);
        unsigned long end = micros();

        updateMemoryPeak();
        float norm = compute_norm(x_state, xref);

        if (as_status.converged == 1) {
            system_dynamics(xn_state, x_state, u_out);
            add_noise(xn_state, RICCATI_NX);
            memcpy(x_state, xn_state, RICCATI_NX * sizeof(float));
        } else {
            Serial.println("WARN: Solver did not converge, skipping dynamics update");
        }

        Serial.printf("%10.4f %10d %10lu\n", norm, as_status.iterations, end - start);
    }
    Serial.printf("solver_workspace=%u\n", static_cast<unsigned>(sizeof(RiccatiActiveSetWorkspace)));
}

void loop() {
}

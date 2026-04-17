#ifndef RICCATI_LTI_H
#define RICCATI_LTI_H

#ifdef __cplusplus
extern "C" {
#endif

#include "riccati_lti_data.h"

#ifndef RICCATI_NX
#define RICCATI_NX 12
#endif
#ifndef RICCATI_NU
#define RICCATI_NU 4
#endif
#ifndef RICCATI_NH
#define RICCATI_NH 10
#endif

#define RICCATI_NX_  RICCATI_NX
#define RICCATI_NU_  RICCATI_NU
#define RICCATI_NH_  RICCATI_NH

typedef struct {
    float p[RICCATI_NX_];
    float p_next[RICCATI_NX_];
    float d_seq[RICCATI_NH_][RICCATI_NU_];
    float tmp_nx[RICCATI_NX_];
    float tmp_nu[RICCATI_NU_];
} RiccatiWorkspace;

void riccati_lti_solve(
    const float *x0,
    const float *xref,
    const float *uref,
    float *u_out,
    float *x_out,
    RiccatiWorkspace *ws
);

void riccati_lti_solve_linear(
    const float *x0,
    const float *q_state,
    const float *q_control,
    float *u_out,
    float *x_out,
    RiccatiWorkspace *ws
);

#ifdef __cplusplus
}
#endif

#endif

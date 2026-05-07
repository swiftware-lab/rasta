#include "riccati_lti.h"
#include <Eigen/Dense>
#include <string.h>

using namespace Eigen;

#define NX  RICCATI_NX_
#define NU  RICCATI_NU_
#define NH  RICCATI_NH_

typedef Matrix<float, NX, 1> VecNx;
typedef Matrix<float, NU, 1> VecNu;

static const Map<const Matrix<float, NX, NX, RowMajor>> A_map(riccati_A);
static const Map<const Matrix<float, NX, NU, RowMajor>> B_map(riccati_B);
static const Map<const Matrix<float, NU, NX, RowMajor>> K_map(riccati_K);
static const Map<const Matrix<float, NX, NX, RowMajor>> AmBKt_map(riccati_AmBKt);
static const Map<const Matrix<float, NU, NU, RowMajor>> Lambda_map(riccati_Lambda);
static const Map<const Matrix<float, NX, NX, RowMajor>> P_map(riccati_P);
static const Map<const VecNx> Q_map(riccati_Q_diag);
static const Map<const VecNu> R_map(riccati_R_diag);

static inline VecNu solve_Quu(const VecNu &rhs) {
    VecNu y = Lambda_map.triangularView<Lower>().solve(rhs);
    return Lambda_map.transpose().triangularView<Upper>().solve(y);
}

void riccati_lti_solve(
    const float *x0,
    const float *xref,
    const float *uref,
    float *u_out,
    float *x_out,
    RiccatiWorkspace *ws
) {
    float *p_ptr = ws->p;
    float *pn_ptr = ws->p_next;

    {
        Map<VecNx> pn(pn_ptr);
        pn.noalias() = -P_map * Map<const VecNx>(xref + NH * NX);
    }

    for (int k = NH - 1; k >= 0; --k) {
        float *tmp = p_ptr; p_ptr = pn_ptr; pn_ptr = tmp;
        Map<VecNx> p(p_ptr);
        Map<VecNx> p_next(pn_ptr);
        Map<const VecNx> xref_k(xref + k * NX);

        VecNx q_k = -(Q_map.array() * xref_k.array()).matrix();

        VecNu rhs = B_map.transpose() * p;
        if (uref) {
            Map<const VecNu> uref_k(uref + k * NU);
            rhs -= R_map.asDiagonal() * uref_k;
        }

        Map<VecNu> dk(ws->d_seq[k]);
        dk = solve_Quu(rhs);

        p_next.noalias() = AmBKt_map * p;
        p_next += q_k;
        if (uref) {
            Map<const VecNu> uref_k(uref + k * NU);
            VecNu Ru = R_map.asDiagonal() * uref_k;
            p_next.noalias() += K_map.transpose() * Ru;
        }
    }

    Map<VecNx> x_init(x_out);
    x_init = Map<const VecNx>(x0);
    for (int k = 0; k < NH; ++k) {
        Map<const VecNx> xk(x_out + k * NX);
        Map<VecNu> uk(u_out + k * NU);
        Map<VecNx> xkp1(x_out + (k + 1) * NX);
        Map<const VecNu> dk(ws->d_seq[k]);

        uk.noalias() = -K_map * xk;
        uk -= dk;
        xkp1.noalias() = A_map * xk;
        xkp1.noalias() += B_map * uk;
    }
}

void riccati_lti_solve_linear(
    const float *x0,
    const float *q_state,
    const float *q_control,
    float *u_out,
    float *x_out,
    RiccatiWorkspace *ws
) {
    float *p_ptr = ws->p;
    float *pn_ptr = ws->p_next;

    {
        Map<VecNx> pn(pn_ptr);
        pn = Map<const VecNx>(q_state + NH * NX);
    }

    for (int k = NH - 1; k >= 0; --k) {
        float *tmp = p_ptr; p_ptr = pn_ptr; pn_ptr = tmp;
        Map<VecNx> p(p_ptr);
        Map<VecNx> p_next(pn_ptr);

        VecNx q_k = Map<const VecNx>(q_state + k * NX);
        Map<const VecNu> qc_k(q_control + k * NU);

        VecNu rhs = B_map.transpose() * p + qc_k;

        Map<VecNu> dk(ws->d_seq[k]);
        dk = solve_Quu(rhs);

        p_next.noalias() = AmBKt_map * p;
        p_next += q_k;
        p_next.noalias() -= K_map.transpose() * qc_k;
    }

    Map<VecNx> x_init(x_out);
    if (x0) {
        x_init = Map<const VecNx>(x0);
    } else {
        x_init.setZero();
    }
    for (int k = 0; k < NH; ++k) {
        Map<const VecNx> xk(x_out + k * NX);
        Map<VecNu> uk(u_out + k * NU);
        Map<VecNx> xkp1(x_out + (k + 1) * NX);
        Map<const VecNu> dk(ws->d_seq[k]);

        uk.noalias() = -K_map * xk;
        uk -= dk;
        xkp1.noalias() = A_map * xk;
        xkp1.noalias() += B_map * uk;
    }
}

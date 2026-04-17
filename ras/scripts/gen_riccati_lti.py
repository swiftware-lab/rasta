#!/usr/bin/env python3

import numpy as np
import os
import sys


def solve_dare(A, B, Q, R, max_iter=1000, tol=1e-10):
    nx, nu = B.shape
    P = Q.copy()
    K = np.zeros((nu, nx))
    for _ in range(max_iter):
        BPB = B.T @ P @ B
        RBPB = R + BPB
        K_new = np.linalg.solve(RBPB, B.T @ P @ A)
        P_new = Q + A.T @ P @ (A - B @ K_new)
        if np.max(np.abs(P_new - P)) < tol and np.max(np.abs(K_new - K)) < tol:
            return P_new, K_new
        P = P_new
        K = K_new
    return P, K


def export_aligned_array(name, data, out):
    flat = np.asarray(data, dtype=np.float32).flatten(order='C')
    n = len(flat)
    out.write(f'static const float {name}[{n}] __attribute__((aligned(4))) = {{\n')
    for i in range(0, n, 8):
        chunk = flat[i:i+8]
        out.write('  ' + ', '.join(f'{v:.9e}f' for v in chunk) + ',\n')
    out.write('};\n\n')


def generate_riccati_lti_header(prob_folder, out_path):
    npz_path = os.path.join(prob_folder, 'rand_prob_osqp_params.npz')
    if not os.path.exists(npz_path):
        raise FileNotFoundError(npz_path)

    data = np.load(npz_path)
    nx = int(data['nx'])
    nu = int(data['nu'])
    Nh = int(data['Nh'])
    Nsim = int(data['Nsim'])

    Q = np.asarray(data['Q'], dtype=np.float64)
    Qf = np.asarray(data['Qf'], dtype=np.float64)
    R = np.asarray(data['R'], dtype=np.float64)
    A = np.asarray(data['A'], dtype=np.float64)
    B = np.asarray(data['B'], dtype=np.float64)
    xbar = np.asarray(data['x_bar'], dtype=np.float64)
    umin = np.asarray(data['umin'], dtype=np.float64).flatten()
    umax = np.asarray(data['umax'], dtype=np.float64).flatten()
    xmin = np.asarray(data['xmin'], dtype=np.float64).flatten()
    xmax = np.asarray(data['xmax'], dtype=np.float64).flatten()

    P, K = solve_dare(A, B, Q, R)
    P_inf = P
    K_inf = K

    RBPB = R + B.T @ P_inf @ B
    Lambda = np.linalg.cholesky(RBPB)

    AmBKt = (A - B @ K_inf).T

    os.makedirs(os.path.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'w') as f:
        f.write("""#ifndef RICCATI_LTI_DATA_H
#define RICCATI_LTI_DATA_H

""")
        f.write(f"#define RICCATI_NX {nx}\n")
        f.write(f"#define RICCATI_NU {nu}\n")
        f.write(f"#define RICCATI_NH {Nh}\n")
        f.write(f"#define RICCATI_NSIM {Nsim}\n\n")

        export_aligned_array("riccati_P", P_inf, f)
        export_aligned_array("riccati_K", K_inf, f)
        export_aligned_array("riccati_Lambda", Lambda, f)
        export_aligned_array("riccati_AmBKt", AmBKt, f)
        export_aligned_array("riccati_A", A, f)
        export_aligned_array("riccati_B", B, f)
        export_aligned_array("riccati_Q_diag", np.diag(Q), f)
        export_aligned_array("riccati_Qf_diag", np.diag(Qf), f)
        export_aligned_array("riccati_R_diag", np.diag(R), f)
        export_aligned_array("riccati_umin", umin, f)
        export_aligned_array("riccati_umax", umax, f)
        export_aligned_array("riccati_xmin", xmin, f)
        export_aligned_array("riccati_xmax", xmax, f)
        export_aligned_array("riccati_Xref", xbar, f)

        f.write("#endif\n")

    print(f"  [OK] Generated {out_path} (nx={nx}, nu={nu}, Nh={Nh})")
    return nx, nu, Nh


if __name__ == "__main__":
    _ras_dir = os.path.normpath(os.path.join(os.path.dirname(__file__), ".."))
    prob_folder = os.environ.get(
        "PROBLEM_FOLDER_OVERRIDE",
        os.path.join(_ras_dir, "problems", "prob_nx12_nu4_nh10"),
    )
    out_path = os.environ.get(
        "RICCATI_OUTPUT",
        os.path.join(_ras_dir, "include", "riccati_lti_data.h"),
    )
    if len(sys.argv) >= 2:
        prob_folder = sys.argv[1]
    if len(sys.argv) >= 3:
        out_path = sys.argv[2]
    generate_riccati_lti_header(prob_folder, out_path)

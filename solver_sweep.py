import numpy as np
import time
import psutil
import os
import matplotlib.pyplot as plt
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve, minres
from scipy.linalg import qr, solve


def get_mem():
    return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2  # MB


def benchmark_kkt_updated():
    sizes = np.arange(100, 501, 100)
    methods = ['Dense Direct', 'Sparse Direct', 'Dense Schur', 'Sparse Schur', 'MINRES']

    time_results = {m: [] for m in methods}
    mem_results = {m: [] for m in methods}

    for n in sizes:
        m = n // 2
        h_diag = np.random.uniform(1, 10, n)
        H_sparse = sp.diags(h_diag)
        H_dense = np.diag(h_diag)
        A_dense = np.random.randn(m, n)
        A_sparse = sp.csc_matrix(A_dense)
        g = np.random.randn(n)
        b = np.random.randn(m)
        rhs = np.concatenate([-g, b])

        # --- 1. Dense Direct ---
        KKT_dense = np.block([[H_dense, A_dense.T], [A_dense, np.zeros((m, m))]])
        m0 = get_mem()
        start = time.perf_counter()
        _ = np.linalg.solve(KKT_dense, rhs)
        time_results['Dense Direct'].append(time.perf_counter() - start)
        mem_results['Dense Direct'].append(get_mem() - m0)

        # --- 2. Sparse Direct ---
        KKT_sparse = sp.bmat([[H_sparse, A_sparse.T], [A_sparse, None]], format='csc')
        m0 = get_mem()
        start = time.perf_counter()
        _ = spsolve(KKT_sparse, rhs)
        time_results['Sparse Direct'].append(time.perf_counter() - start)
        mem_results['Sparse Direct'].append(get_mem() - m0)

        # --- 3. Dense Schur ---
        m0 = get_mem()
        start = time.perf_counter()
        H_inv_diag = 1.0 / h_diag
        S_dense = A_dense @ (H_inv_diag[:, None] * A_dense.T)
        rhs_s = b + A_dense @ (H_inv_diag * g)
        _ = np.linalg.solve(S_dense, rhs_s)
        time_results['Dense Schur'].append(time.perf_counter() - start)
        mem_results['Dense Schur'].append(get_mem() - m0)

        # --- 4. Sparse Schur ---
        m0 = get_mem()
        start = time.perf_counter()
        H_inv_sp = sp.diags(1.0 / h_diag)
        S_sparse = A_sparse @ H_inv_sp @ A_sparse.T
        rhs_s_sp = b + A_sparse @ (H_inv_sp @ g)
        _ = spsolve(S_sparse, rhs_s_sp)
        time_results['Sparse Schur'].append(time.perf_counter() - start)
        mem_results['Sparse Schur'].append(get_mem() - m0)

        # --- 5. MINRES (Iterative) ---
        m0 = get_mem()
        start = time.perf_counter()
        _, _ = minres(KKT_sparse, rhs)
        time_results['MINRES'].append(time.perf_counter() - start)
        mem_results['MINRES'].append(get_mem() - m0)

    # Plotting
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    for m in methods:
        ax1.plot(sizes, time_results[m], marker='o', label=m)
        ax2.plot(sizes, mem_results[m], marker='s', label=m)

    ax1.set_title("Execution Time (s)")
    ax1.set_xlabel("Matrix Size (N)")
    ax1.set_ylabel("Seconds")
    ax1.legend()
    ax1.grid(True)

    ax2.set_title("Memory Usage (MB)")
    ax2.set_xlabel("Matrix Size (N)")
    ax2.set_ylabel("Incremental MB")
    ax2.legend()
    ax2.grid(True)

    plt.tight_layout()
    plt.show()


benchmark_kkt_updated()
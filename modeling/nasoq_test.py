
from smp_format import load_smp
from nasoq import Nasoq, NasoqCG, NasoqCGDiagonal, NasoqConfig, NasoqGMRES, NasoqGMRESDiagonal
from utils import make_sparse_kkt
import numpy as np
import scipy.sparse as sp
import cvxopt
from cvxopt import matrix

from utils import kkt_conditions
import time
from os import listdir, makedirs
from os.path import isfile, join, exists


def time_qp_solver(solver_obj, qp_name=None):
    start_time = time.time()
    try:
        sol = solver_obj.solve()
    except Exception as e:
        print("Error in solving the problem: ", e)
        return None, None
    solver_obj.stats['Total Time (sec)'] = time.time() - start_time
    solver_obj.get_kkt_condition_norms()
    if qp_name is not None:
        solver_obj.stats['QP Problem Name'] = qp_name
    return sol, solver_obj.stats


def time_osqp_solver(H, q, A, b, C, d, stats):
    if A is None:
        A = sp.csr_matrix((0, H.shape[1]))
        b = np.zeros((0, 1))
    else:
        A = A.reshape((A.shape[0], A.shape[1]))
        b = b.reshape((b.shape[0], 1))
    if C is None:
        C = sp.csr_matrix((0, H.shape[1]))
        d = np.zeros((0, 1))
    else:
        C = C.reshape((C.shape[0], C.shape[1]))
        d = d.reshape((d.shape[0], 1))

    P1 = matrix(H.todense())
    q1 = matrix(q)
    G1, h1, A1, b1 = None, None, None, None
    if C is not None:
        G1 = matrix(C.todense())
        h1 = matrix(d)
    if A is not None:
        A1 = matrix(A.todense())
        b1 = matrix(b)

    # Solve the QP problem
    start_time = time.time()
    sol = cvxopt.solvers.qp(P1, q1, G1, h1, A1, b1, options={'show_progress': False, 'maxiters': stats['Max Iterations']})
    elapsed = time.time() - start_time
    stats_osqp = {'Solver Name': 'OSQP', 'Memory Usage (bytes)': 0, 'Total Time (sec)': elapsed,
            'Iterations': sol['iterations'], 'Linear Solver Time (sec)': -1, 'Sparsity Level': -1, 'Fill Factor': -1,
            'Sparsification Threshold': -1, 'Max Iterations': stats['Max Iterations'], 'Tolerance': 1e-06,
            'Diagonal Perturbation': 1e-10, 'GMRES Restart': 20, 'Linear Solver Max Iter': 10, 'Converged': True,
            'stationarity': 0, 'primal_feasibility': 0, 'complementarity': 0.0,
            'non_negativity': 0, 'QP Problem Name': stats['QP Problem Name']}
    kkt_dict = kkt_conditions(sol['x'], sol['y'], sol['z'], H, q, A, b, C, d)
    for key in kkt_dict:
        stats[key] = kkt_dict[key]
    KKT = make_sparse_kkt(H, A, C)
    # add a petrubation to the diagonal
    KKT = KKT + sp.eye(KKT.shape[0]) * 1e-1
    # factorize the KKT matrix
    s_lu = sp.linalg.splu(KKT.tocsc())
    stats_osqp['Memory Usage (bytes)'] = s_lu.L.nnz * 8
    return sol, stats_osqp


if __name__ == '__main__':
    # Download yml files from the nasoq website and put them in a directory, dir_name
    dir_name = '/Users/kazem/Downloads/Mpclib/'
    #dir_name = '/home/kazem/Downloads/Mpclib/'
    # get list of yml files in the directory
    files = [f for f in listdir(dir_name) if isfile(join(dir_name, f)) and f.endswith('.yml')]
    files = sorted(files, key=lambda x: int(x.split('_')[0].split('test')[1]))
    final_log = []
    files = ['test03_0.yml']
    for file_name in files:
        QP_data = load_smp(join(dir_name, file_name))
        H = QP_data['Quadratic']
        H = H.tocsr()
        q = QP_data['Linear']
        if 'Equality' in QP_data:
            A = QP_data['Equality']
            b = QP_data['Equality bounds']
        else:
            A = None
            b = None
        # b = QP_data['Fixed']
        if 'Inequality' in QP_data:
            C = QP_data['Inequality']
            C = C.tocsr()
            d = QP_data['Inequality u-bounds']
        else:
            C = None
            d = None
        print("QP Problem Name: ", file_name)
        sol_direct, stats_direct = time_qp_solver(Nasoq(H, q, A, b, C, d), file_name)
        final_log.append(stats_direct)
        print("Direct solver stats: ", stats_direct)
        for max_ites in [10, 20, 30, 40]:
            sol_cg_diag, stats_cg_diag = time_qp_solver(NasoqCGDiagonal(H, q, A, b, C, d, NasoqConfig(max_iter=max_ites)), file_name)
            print("CG Diagonal solver stats: ", stats_cg_diag)
            final_log.append(stats_cg_diag)
        for fill_f in [4, 6, 8]:
            for sparse_threshold in [1e-6, 1e-4, 1e-2]:
                for max_ites in [10, 20, 30, 40]:
                    nasoq_solver = NasoqCG(H, q, A, b, C, d, NasoqConfig(sparsification_threshold=sparse_threshold, max_iter=max_ites, fill_factor=fill_f))
                    sol, stats = time_qp_solver(nasoq_solver, file_name)
                    print("CG spars Solver stats: ", stats)
                    final_log.append(stats)

        for max_ites in [10, 20, 30, 40]:
            for restart_factor in [2, 4, 6, 8, 20]:
                sol_gmres_diag, stats_gmres_diag = time_qp_solver(NasoqGMRESDiagonal(H, q, A, b, C, d, NasoqConfig(max_iter=max_ites, gmres_restart=restart_factor)), file_name)
                print("GMRES Diagonal solver stats: ", stats_gmres_diag)
                final_log.append(stats_gmres_diag)
        for fill_f in [4, 6, 8]:
            for sparse_threshold in [1e-6, 1e-4, 1e-2]:
                for max_ites in [10, 20, 30, 40]:
                    for restart_factor in [2, 4, 6, 8, 20]:
                        nasoq_solver = NasoqGMRES(H, q, A, b, C, d, NasoqConfig(sparsification_threshold=sparse_threshold, max_iter=max_ites, gmres_restart=restart_factor, fill_factor=fill_f))
                        sol_gmres, stats_gmres = time_qp_solver(nasoq_solver, file_name)
                        print("GMRes spars Solver stats: ", stats_gmres)
                        final_log.append(stats_gmres)

        sol_osqp, stats_osqp = time_osqp_solver(H, q, A, b, C, d, stats_direct)
        print("OSQP solver stats: ", stats_osqp)
        final_log.append(stats_osqp)

    # remove all None elements from final log
    final_log = [log for log in final_log if log is not None]
    # write the final log to a file
    if not exists('logs'):
        makedirs('logs')
    # make it dataframe
    import pandas as pd
    df = pd.DataFrame(final_log)
    df.to_csv('logs/final_log.csv', index=False)






def small_test():
    # H = np.array([[2.0, .0], [0.0, 2.0]])
    # H_sparse = sp.csr_matrix(H)
    # q = np.array([-4.0, -4.0])
    # A = np.zeros((0, H.shape[1])) #np.array([[1.0, 1.0]])
    # A_sparse = sp.csr_matrix(A)
    # b = np.zeros((0, 1)) #np.array([1.0])
    # C = np.array([[2.0, 1.0], [1.0, -1.0], [-1.0, -1.0], [-2.0, 1.0]])
    # C_sparse = sp.csr_matrix(C)
    # d = np.array([[2.0], [1.0], [1.0], [2.0]])

    H = np.array([[2.0, .0], [0.0, 2.0]])
    H_sparse = sp.csr_matrix(H)
    q = np.array([-4.0, -4.0])
    A = np.array([[1.0, 1.0]])
    A_sparse = None
    b = None
    C = np.array([[1.0, .0], [.0, 1.0]])
    C_sparse = sp.csr_matrix(C)
    d = np.array([-1.0, -1.0])

    # Convert problem data to cvxopt matrices
    P1 = matrix(H)
    q1 = matrix(q)
    G1 = matrix(C)
    h1 = matrix(d)
    A1 = None
    b1 = None

    # Solve the QP problem
    sol = cvxopt.solvers.qp(P1, q1, G1, h1, A1, b1)

    # Print results
    print(sol['x'])
    print(sol['y'])
    print(sol['z'])

    nasoq_solver = Nasoq(H_sparse, q, A_sparse, b, C_sparse, d)
    sol = nasoq_solver.solve()
    print(sol)
    print(nasoq_solver.get_kkt_condition_norms())


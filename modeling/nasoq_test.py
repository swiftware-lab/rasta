
from smp_format import load_smp
from nasoq import Nasoq, NasoqCG, NasoqConfig, NasoqGMRES
from utils import make_sparse_kkt
import numpy as np
import scipy.sparse as sp
import cvxopt
from cvxopt import matrix
import csv

from utils import kkt_conditions
import time
from os import listdir, makedirs
from os.path import isfile, join, exists

# Try to import HPIPM (optional)
try:
    from hpipm_python import *
    from hpipm_python.common import *
    HPIPM_AVAILABLE = True
except ImportError:
    HPIPM_AVAILABLE = False
    print("Warning: HPIPM not available, skipping HPIPM tests")

# Try to import OSQP (optional)
try:
    import osqp
    OSQP_AVAILABLE = True
except ImportError:
    OSQP_AVAILABLE = False
    print("Warning: OSQP not available, skipping OSQP tests")


# CSV columns for consistent output
CSV_COLUMNS = [
    'QP Problem Name', 'Solver Name', 'Converged', 'Iterations',
    'Total Time (sec)', 'Linear Solver Time (sec)', 'Preconditioner Time (sec)',
    'Memory Usage (bytes)', 'Fill Factor', 'Sparsification Threshold',
    'Max Iterations', 'Tolerance', 'Diagonal Perturbation',
    'GMRES Restart', 'Linear Solver Max Iter',
    'stationarity', 'primal_feasibility', 'complementarity', 'non_negativity'
]


def write_stats_to_csv(writer, stats):
    """Write a single stats dict to CSV, handling missing keys."""
    if stats is None:
        return
    row = {col: stats.get(col, '') for col in CSV_COLUMNS}
    writer.writerow(row)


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


def time_cvxopt_solver(H, q, A, b, C, d, qp_name):
    """Solve QP using CVXOPT: min 0.5*x'Hx + q'x s.t. Ax=b, Cx<=d"""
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
    sol = cvxopt.solvers.qp(P1, q1, G1, h1, A1, b1, options={'show_progress': False, 'maxiters': 1000})
    elapsed = time.time() - start_time
    
    stats_cvxopt = {
        'Solver Name': 'CVXOPT', 
        'QP Problem Name': qp_name,
        'Total Time (sec)': elapsed,
        'Linear Solver Time (sec)': elapsed,
        'Preconditioner Time (sec)': 0,
        'Iterations': sol['iterations'], 
        'Converged': sol['status'] == 'optimal',
        'Memory Usage (bytes)': 0,
        'Fill Factor': -1,
        'Sparsification Threshold': -1, 
        'Max Iterations': 1000, 
        'Tolerance': 1e-06,
        'Diagonal Perturbation': 0, 
        'GMRES Restart': -1, 
        'Linear Solver Max Iter': -1,
    }
    
    # Compute KKT conditions
    kkt_dict = kkt_conditions(sol['x'], sol['y'], sol['z'], H, q, A, b, C, d)
    stats_cvxopt.update(kkt_dict)
    
    return sol, stats_cvxopt


def time_osqp_solver(H, q, A, b, C, d, qp_name):
    """Solve QP using OSQP: min 0.5*x'Px + q'x s.t. l <= Ax <= u"""
    if not OSQP_AVAILABLE:
        return None, None
    
    n = H.shape[0]
    ne = A.shape[0] if A is not None else 0
    ng = C.shape[0] if C is not None else 0
    
    try:
        # OSQP format: min 0.5*x'Px + q'x s.t. l <= Ax <= u
        # Convert: Ax=b -> l=b, u=b; Cx<=d -> l=-inf, u=d
        P = H.tocsc() if sp.issparse(H) else sp.csc_matrix(H)
        q_vec = q.flatten()
        
        # Stack equality and inequality constraints
        constraint_rows = []
        l_vec = []
        u_vec = []
        
        if A is not None and ne > 0:
            A_sp = A.tocsc() if sp.issparse(A) else sp.csc_matrix(A)
            constraint_rows.append(A_sp)
            b_flat = b.flatten()
            l_vec.extend(b_flat)
            u_vec.extend(b_flat)
        
        if C is not None and ng > 0:
            C_sp = C.tocsc() if sp.issparse(C) else sp.csc_matrix(C)
            constraint_rows.append(C_sp)
            d_flat = d.flatten()
            l_vec.extend([-np.inf] * ng)
            u_vec.extend(d_flat)
        
        if len(constraint_rows) > 0:
            A_osqp = sp.vstack(constraint_rows, format='csc')
        else:
            A_osqp = sp.csc_matrix((0, n))
        
        l = np.array(l_vec) if l_vec else np.array([])
        u = np.array(u_vec) if u_vec else np.array([])
        
        # Create OSQP solver
        solver = osqp.OSQP()
        solver.setup(P=P, q=q_vec, A=A_osqp, l=l, u=u, 
                     verbose=False, eps_abs=1e-8, eps_rel=1e-8, max_iter=10000)
        
        # Solve
        start_time = time.time()
        result = solver.solve()
        elapsed = time.time() - start_time
        
        converged = result.info.status == 'solved'
        
        # Extract solution
        x_sol = result.x.reshape(-1, 1)
        # OSQP dual: y corresponds to constraints, split into equality and inequality
        y_sol = result.y[:ne].reshape(-1, 1) if ne > 0 else np.zeros((0, 1))
        z_sol = result.y[ne:].reshape(-1, 1) if ng > 0 else np.zeros((0, 1))
        
        stats_osqp = {
            'Solver Name': 'OSQP',
            'QP Problem Name': qp_name,
            'Total Time (sec)': elapsed,
            'Linear Solver Time (sec)': elapsed,
            'Preconditioner Time (sec)': 0,
            'Iterations': result.info.iter,
            'Converged': converged,
            'Memory Usage (bytes)': 0,
            'Fill Factor': -1,
            'Sparsification Threshold': -1,
            'Max Iterations': 10000,
            'Tolerance': 1e-8,
            'Diagonal Perturbation': 0,
            'GMRES Restart': -1,
            'Linear Solver Max Iter': -1,
        }
        
        # Compute KKT conditions
        if A is None:
            A_kkt = sp.csr_matrix((0, n))
            b_kkt = np.zeros((0, 1))
        else:
            A_kkt = A if sp.issparse(A) else sp.csr_matrix(A)
            b_kkt = b.reshape(-1, 1)
        if C is None:
            C_kkt = sp.csr_matrix((0, n))
            d_kkt = np.zeros((0, 1))
        else:
            C_kkt = C if sp.issparse(C) else sp.csr_matrix(C)
            d_kkt = d.reshape(-1, 1)
        
        kkt_dict = kkt_conditions(x_sol, y_sol, z_sol, H, q, A_kkt, b_kkt, C_kkt, d_kkt)
        stats_osqp.update(kkt_dict)
        
        sol = {'x': x_sol, 'y': y_sol, 'z': z_sol}
        return sol, stats_osqp
        
    except Exception as e:
        print(f"  OSQP error: {e}")
        return None, None


def time_hpipm_solver(H, q, A, b, C, d, qp_name):
    """Solve QP using HPIPM: min 0.5*x'Hx + q'x s.t. Ax=b, Cx<=d"""
    if not HPIPM_AVAILABLE:
        return None, None
    
    n = H.shape[0]
    ne = A.shape[0] if A is not None else 0
    ng = C.shape[0] if C is not None else 0
    
    try:
        # Convert to dense numpy arrays
        H_dense = H.toarray() if sp.issparse(H) else np.array(H)
        q_flat = q.flatten()
        
        # Set up dimensions
        dim = hpipm_dense_qp_dim()
        dim.set('nv', n)   # number of variables
        dim.set('ne', ne)  # number of equality constraints
        dim.set('nb', 0)   # number of box constraints
        dim.set('ng', ng)  # number of general inequality constraints
        
        # Create QP object
        qp = hpipm_dense_qp(dim)
        qp.set('H', H_dense)
        qp.set('g', q_flat)
        
        # Equality constraints: Ax = b
        if A is not None and ne > 0:
            A_dense = A.toarray() if sp.issparse(A) else np.array(A)
            b_flat = b.flatten()
            qp.set('A', A_dense)
            qp.set('b', b_flat)
        
        # Inequality constraints: Cx <= d (set lg_mask to disable lower bounds)
        if C is not None and ng > 0:
            C_dense = C.toarray() if sp.issparse(C) else np.array(C)
            d_flat = d.flatten()
            qp.set('C', C_dense)
            qp.set('ug', d_flat)
            qp.set('lg', -1e12 * np.ones(ng))  # Large negative lower bound
            qp.set('lg_mask', np.zeros(ng))    # Disable lower bounds
        
        # Solution object
        qp_sol = hpipm_dense_qp_sol(dim)
        
        # Solver arguments
        mode = 'speed'
        arg = hpipm_dense_qp_solver_arg(dim, mode)
        arg.set('mu0', 1e4)
        arg.set('iter_max', 100)
        arg.set('tol_stat', 1e-8)
        arg.set('tol_eq', 1e-8)
        arg.set('tol_ineq', 1e-8)
        arg.set('tol_comp', 1e-8)
        arg.set('reg_prim', 1e-12)
        
        # Create solver and solve
        solver = hpipm_dense_qp_solver(dim, arg)
        
        start_time = time.time()
        solver.solve(qp, qp_sol)
        elapsed = time.time() - start_time
        
        # Get solver status
        status = solver.get('status')
        iters = solver.get('iter')
        converged = (status == 0)
        
        # Extract solution
        x_sol = qp_sol.get('v').reshape(-1, 1)
        y_sol = qp_sol.get('pi').reshape(-1, 1) if ne > 0 else np.zeros((0, 1))
        z_sol = qp_sol.get('lam_ug').reshape(-1, 1) if ng > 0 else np.zeros((0, 1))
        
        stats_hpipm = {
            'Solver Name': 'HPIPM',
            'QP Problem Name': qp_name,
            'Total Time (sec)': elapsed,
            'Linear Solver Time (sec)': elapsed,
            'Preconditioner Time (sec)': 0,
            'Iterations': iters,
            'Converged': converged,
            'Memory Usage (bytes)': 0,
            'Fill Factor': -1,
            'Sparsification Threshold': -1,
            'Max Iterations': 100,
            'Tolerance': 1e-8,
            'Diagonal Perturbation': 0,
            'GMRES Restart': -1,
            'Linear Solver Max Iter': -1,
        }
        
        # Compute KKT conditions
        if A is None:
            A_kkt = sp.csr_matrix((0, n))
            b_kkt = np.zeros((0, 1))
        else:
            A_kkt = A if sp.issparse(A) else sp.csr_matrix(A)
            b_kkt = b.reshape(-1, 1)
        if C is None:
            C_kkt = sp.csr_matrix((0, n))
            d_kkt = np.zeros((0, 1))
        else:
            C_kkt = C if sp.issparse(C) else sp.csr_matrix(C)
            d_kkt = d.reshape(-1, 1)
        
        kkt_dict = kkt_conditions(x_sol, y_sol, z_sol, H, q, A_kkt, b_kkt, C_kkt, d_kkt)
        stats_hpipm.update(kkt_dict)
        
        sol = {'x': x_sol, 'y': y_sol, 'z': z_sol}
        return sol, stats_hpipm
        
    except Exception as e:
        print(f"  HPIPM error: {e}")
        return None, None


if __name__ == '__main__':
    dir_name = './data_0/'
    files = [f for f in listdir(dir_name) if isfile(join(dir_name, f)) and f.endswith('.yml')]
    files = sorted(files)  # Sort for reproducibility
    
    # Create logs directory
    if not exists('logs'):
        makedirs('logs')
    
    # Backup existing results before overwriting
    import shutil
    from datetime import datetime
    csv_path = 'logs/final_log_0.csv'
    if exists(csv_path):
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        backup_path = f'logs/final_log_backup_{timestamp}.csv'
        shutil.copy(csv_path, backup_path)
        print(f"Backed up existing results to {backup_path}")
    
    # Open CSV file and write header
    csv_file = open('logs/final_log.csv', 'w', newline='')
    writer = csv.DictWriter(csv_file, fieldnames=CSV_COLUMNS)
    writer.writeheader()
    csv_file.flush()
    
    try:
        for file_idx, file_name in enumerate(files):
            print(f"\n[{file_idx+1}/{len(files)}] QP Problem: {file_name}")
            
            QP_data = load_smp(join(dir_name, file_name))
            H = QP_data['Quadratic'].tocsr()
            q = QP_data['Linear']
            A = QP_data.get('Equality')
            b = QP_data.get('Equality bounds')
            C = QP_data.get('Inequality')
            if C is not None:
                C = C.tocsr()
            d = QP_data.get('Inequality u-bounds')
            
            # NASOQ Direct
            sol_direct, stats_direct = time_qp_solver(Nasoq(H, q, A, b, C, d), file_name)
            print(f"  Direct: conv={stats_direct['Converged']}, iter={stats_direct['Iterations']}, time={stats_direct['Total Time (sec)']:.4f}s")
            write_stats_to_csv(writer, stats_direct)
            csv_file.flush()
            
            # NASOQ CG with ILU preconditioner
            # Sweep: fill_factor, sparsification_threshold, linear_solve_max_iter
            for fill_f in [4, 10]:
                for sparse_th in [1e-4, 1e-2]:
                    for lin_iter in [5, 10, 20]:
                        config = NasoqConfig(sparsification_threshold=sparse_th, linear_solve_max_iter=lin_iter, fill_factor=fill_f)
                        sol, stats = time_qp_solver(NasoqCG(H, q, A, b, C, d, config), file_name)
                        if stats:
                            prec_time = stats.get('Preconditioner Time (sec)', 0)
                            solve_time = stats.get('Linear Solver Time (sec)', 0)
                            print(f"  CG(fill={fill_f},sp={sparse_th:.0e},lin_iter={lin_iter}): conv={stats['Converged']}, prec={prec_time:.4f}s, solve={solve_time:.4f}s")
                        write_stats_to_csv(writer, stats)
                        csv_file.flush()

            # NASOQ GMRES with ILU preconditioner
            # Sweep: fill_factor, sparsification_threshold, linear_solve_max_iter, gmres_restart
            for fill_f in [4, 10]:
                for sparse_th in [1e-4, 1e-2]:
                    for lin_iter in [5, 10, 20]:
                        for restart in [5, 15]:
                            config = NasoqConfig(sparsification_threshold=sparse_th, linear_solve_max_iter=lin_iter, gmres_restart=restart, fill_factor=fill_f)
                            sol, stats = time_qp_solver(NasoqGMRES(H, q, A, b, C, d, config), file_name)
                            if stats:
                                prec_time = stats.get('Preconditioner Time (sec)', 0)
                                solve_time = stats.get('Linear Solver Time (sec)', 0)
                                print(f"  GMRES(fill={fill_f},sp={sparse_th:.0e},lin_iter={lin_iter},rst={restart}): conv={stats['Converged']}, prec={prec_time:.4f}s, solve={solve_time:.4f}s")
                            write_stats_to_csv(writer, stats)
                            csv_file.flush()

            # CVXOPT (interior-point baseline)
            sol_cvxopt, stats_cvxopt = time_cvxopt_solver(H, q, A, b, C, d, file_name)
            print(f"  CVXOPT: conv={stats_cvxopt['Converged']}, iter={stats_cvxopt['Iterations']}, time={stats_cvxopt['Total Time (sec)']:.4f}s")
            write_stats_to_csv(writer, stats_cvxopt)
            csv_file.flush()
            
            # OSQP (ADMM-based)
            if OSQP_AVAILABLE:
                sol_osqp, stats_osqp = time_osqp_solver(H, q, A, b, C, d, file_name)
                if stats_osqp:
                    print(f"  OSQP: conv={stats_osqp['Converged']}, iter={stats_osqp['Iterations']}, time={stats_osqp['Total Time (sec)']:.4f}s")
                    write_stats_to_csv(writer, stats_osqp)
                    csv_file.flush()
            
            # HPIPM (interior-point)
            if HPIPM_AVAILABLE:
                sol_hpipm, stats_hpipm = time_hpipm_solver(H, q, A, b, C, d, file_name)
                if stats_hpipm:
                    print(f"  HPIPM: conv={stats_hpipm['Converged']}, iter={stats_hpipm['Iterations']}, time={stats_hpipm['Total Time (sec)']:.4f}s")
                    write_stats_to_csv(writer, stats_hpipm)
                    csv_file.flush()
            
    finally:
        csv_file.close()
        print(f"\nResults saved to logs/final_log.csv")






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

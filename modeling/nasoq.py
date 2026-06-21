import numpy as np
from utils import make_sparse_kkt, constraint_satisfaction, gather_matrix, get_row, kkt_conditions, remove_below_threshold
import scipy.sparse as sp
import logging
import colorlog
import scipy.sparse.linalg as ss
import time




# Basic configuration
handler = colorlog.StreamHandler()
handler.setFormatter(colorlog.ColoredFormatter('%(log_color)s%(levelname)s:%(message)s'))
handler.setFormatter(colorlog.ColoredFormatter('%(log_color)s%(levelname)s:%(message)s',
                                              log_colors={'DEBUG': 'cyan',
                                                         'INFO': 'green',
                                                         'WARNING': 'yellow',
                                                         'ERROR': 'red',
                                                         'CRITICAL': 'red,bg_white'}))

logger = logging.getLogger(__name__)
logger.addHandler(handler)

#logger.setLevel(logging.DEBUG)


def inverse_permutation(p):
    n = len(p)
    p_inv = np.zeros(n, dtype=int)
    for i in range(n):
        p_inv[p[i]] = i
    return p_inv


def solve_prec(x_in, L, U, perm_r, perm_c):
    p_inv_in = inverse_permutation(perm_r)
    y = ss.spsolve_triangular(L.tocsr(), x_in[p_inv_in], lower=True)
    z = ss.spsolve_triangular(U.tocsr(), y, lower=False)
    x_orig = z[perm_c]
    return x_orig

class NasoqConfig:
    def __init__(self, max_iter=1000, tol=1e-6, verbose=False, diag_perturb=1e-8, fill_factor=10,
                 sparsification_threshold=1e-2, linear_solve_max_iter=10, gmres_restart=4):
        self.max_iter = max_iter
        self.tol = tol
        self.verbose = verbose
        self.diag_perturb = diag_perturb
        self.fill_factor = fill_factor
        self.sparsification_threshold = sparsification_threshold
        self.linear_solve_max_iter = linear_solve_max_iter
        self.gmres_restart = gmres_restart
        self.compute_ev = True


class Nasoq:
    def __init__(self, H, q, A, b, C, d, config=NasoqConfig()):
        self.H = H.reshape((H.shape[0], H.shape[1]))
        self.q = q.reshape((q.shape[0], 1))
        if A is None:
            self.A = sp.csr_matrix((0, H.shape[1]))
            self.b = np.zeros((0, 1))
        else:
            self.A = A.reshape((A.shape[0], A.shape[1]))
            self.b = b.reshape((b.shape[0], 1))
        if C is None:
            self.C = sp.csr_matrix((0, H.shape[1]))
            self.d = np.zeros((0, 1))
        else:
            self.C = C.reshape((C.shape[0], C.shape[1]))
            self.d = d.reshape((d.shape[0], 1))
        self.config = config
        self.primal, self.dual_eq = np.zeros((self.H.shape[0], 1)), np.zeros((self.A.shape[0], 1))
        self.dual_ineq, self.dual_ineq_final = np.zeros((self.C.shape[0], 1)), np.zeros((self.C.shape[0], 1))
        self.stats = {'Solver Name': "Nasoq-Direct", 'Memory Usage (bytes)': 0, 'Total Time (sec)': 0, 'Iterations': 0
                      , 'Linear Solver Time (sec)': 0, 'Sparsity Level': 0, 'Fill Factor': self.config.fill_factor,
                      'Sparsification Threshold': self.config.sparsification_threshold, 'Max Iterations': self.config.max_iter,
                      'Tolerance': self.config.tol, 'Diagonal Perturbation': self.config.diag_perturb,
                      'GMRES Restart': self.config.gmres_restart, 'Linear Solver Max Iter': self.config.linear_solve_max_iter,
                      'Converged': False, 'Eigenvalues Max': [], 'Eigenvalues Min': []}

    def get_descent(self, KKT, b):
        # add diagonal perturbation
        #KKT = KKT + sp.diags(np.ones(KKT.shape[0]) * self.config.diag_perturb, 0)
        # solver sparse linear system
        start_time = time.time()
        s_lu = sp.linalg.splu(KKT.tocsc())
        x = s_lu.solve(b)
        elapsed_time = time.time() - start_time
        self.stats['Linear Solver Time (sec)'] += elapsed_time
        self.stats['Memory Usage (bytes)'] = np.max([self.stats['Memory Usage (bytes)'], s_lu.L.nnz * 8])
        self.stats['Sparsity Level'] = np.sum(KKT.toarray() != 0) / (KKT.shape[0] * KKT.shape[1])
        if self.config.compute_ev:
            ev = np.linalg.eigvals(KKT.toarray())
            max_ev, min_ev = np.max(ev), np.min(ev)
            tmp = self.stats['Eigenvalues Max']
            tmp.append(max_ev)
            self.stats['Eigenvalues Max'] = tmp
            tmp = self.stats['Eigenvalues Min']
            tmp.append(min_ev)
            self.stats['Eigenvalues Min'] = tmp
        #KKT = KKT - sp.diags(np.ones(KKT.shape[0]) * self.config.diag_perturb, 0)
        # log residual
        logger.info("Residual direct: %f", np.linalg.norm(KKT.dot(x.reshape((KKT.shape[0], 1))) - b))
        return x

    def step_size(self, alpha,
                  pi, mu, active_set, C_act, d_act):
        t1, t2, drp_idx = np.inf, np.inf, -1
        min_mu = np.min(mu) if len(active_set) > 0 else 0
        if len(active_set) <= 0 and min_mu <= 0:
            t1 = np.inf
        else:
            for i in range(len(mu)):
                if mu[i] > 0:
                    if self.dual_ineq[i]/mu[i] < t1:
                        t1 = (self.dual_ineq[i]/mu[i]).item()
                        drp_idx = i
        if np.linalg.norm(alpha) > 0 and C_act is not None and d_act is not None:
            # Check dimensions before indexing
            numer = C_act.dot(self.primal) - d_act
            denom = C_act.dot(alpha)
            if numer.size > 0 and denom.size > 0:
                denom_val = denom.flatten()[0]
                if abs(denom_val) > 1e-14:
                    t2 = numer.flatten()[0] / denom_val
        return t1, t2, drp_idx

    def constraint_satisfaction(self):
        return constraint_satisfaction(self.C, self.d, self.primal, self.config.tol)

    def get_primal_dual(self, kkt_answer):
        primal = kkt_answer[:self.H.shape[0]]
        primal = primal.reshape((self.H.shape[0], 1))
        dual_eq = kkt_answer[self.H.shape[0]:self.H.shape[0] + self.A.shape[0]]
        dual_eq = dual_eq.reshape((self.A.shape[0], 1))
        dual_ineq = kkt_answer[self.H.shape[0] + self.A.shape[0]:]
        dual_ineq = dual_ineq.reshape((len(kkt_answer) - (self.H.shape[0] + self.A.shape[0]), 1))
        return primal, dual_eq, dual_ineq

    def get_kkt_condition_norms(self, norm_type=np.inf):
        kkt_cond = kkt_conditions(self.primal, self.dual_eq, self.dual_ineq_final, self.H, self.q, self.A, self.b,
                                       self.C, self.d, norm_type)
        for key in kkt_cond:
            self.stats[key] = kkt_cond[key]
        return kkt_cond

    def get_active_constraint_rhs(self, active_set, add_idx):
        if self.C is None or self.C.shape[0] == 0:
            return None, None
        act_const = self.C[add_idx, :].T.toarray()
        new_rhs = np.concatenate([act_const, np.zeros((self.A.shape[0] + len(active_set), 1))])
        return act_const, new_rhs

    def update_dual_ineq_final(self, active_set):
        for i in range(len(active_set)):
            self.dual_ineq_final[active_set[i]] = self.dual_ineq[i]
        return self.dual_ineq_final

    def solve(self):
        active_set, k, sol = [], 0, {'x': None, 'y': None, 'z': None}
        c_act_mat = sp.csr_matrix((0, self.H.shape[1]))
        kkt_matrix = make_sparse_kkt(self.H, self.A, c_act_mat)
        descent = self.get_descent(kkt_matrix, np.concatenate([-self.q, self.b]))
        self.primal, self.dual_eq, self.dual_ineq = self.get_primal_dual(descent)
        error, add_idx, num_violated = self.constraint_satisfaction()
        logger.info("Initial error: %f num violated: %d ", error, num_violated)
        # d_add: bound for the constraint being added (single value)
        _, d_add = gather_matrix(self.C, self.d, [add_idx])
        act_const, new_rhs = self.get_active_constraint_rhs(active_set, add_idx)
        while num_violated > 0 and k < self.config.max_iter:
            descent = self.get_descent(kkt_matrix, new_rhs)
            if descent is None:
                return {'x': self.primal, 'y': self.dual_eq, 'z': self.dual_ineq_final}
            alpha, pi, mu = self.get_primal_dual(descent)
            # Pass d_add (bound for constraint being added), not d_act (all active)
            t1, t2, drp_idx = self.step_size(alpha, pi, mu, active_set, act_const.T, d_add)
            t = np.min([t1, t2])
            if t == np.inf:
                return sol
            elif t == t1 and t2 == np.inf:
                self.dual_eq = self.dual_eq - t * pi
                self.dual_ineq = self.dual_ineq - t * mu
                self.update_dual_ineq_final(active_set)
                logger.debug("------ Dual Step: Dropping constraint %d with t: %f", active_set[drp_idx], t)
                active_set.remove(active_set[drp_idx])
                # remove row drp_idx from dual_ineq
                self.dual_ineq = np.delete(self.dual_ineq, drp_idx, axis=0)
            else:
                self.primal = self.primal - t * alpha
                self.dual_eq = self.dual_eq - t * pi

                if t == t2:
                    self.dual_ineq = np.concatenate([self.dual_ineq, np.zeros((1, 1))]) - t * np.concatenate(
                        [mu, -np.ones((1, 1))])
                    active_set.append(add_idx)
                    logger.debug("Primal: Adding constraint: %d, t = %f", add_idx, t)
                else:
                    self.update_dual_ineq_final(active_set)
                    logger.debug("Dropping constraint: %d with t %f", active_set[drp_idx], t)
                    active_set.remove(active_set[drp_idx])
                    self.dual_ineq = np.delete(self.dual_ineq, drp_idx, axis=0)

            k += 1
            error, add_idx, num_violated = self.constraint_satisfaction()
            logging.info("Iteration: %d, error %f, num violated %d: ", k, error, num_violated)
            c_act_mat, _ = gather_matrix(self.C, self.d, active_set)
            kkt_matrix = make_sparse_kkt(self.H, self.A, c_act_mat)
            # d_add: bound for the NEW constraint being added
            _, d_add = gather_matrix(self.C, self.d, [add_idx])
            act_const, new_rhs = self.get_active_constraint_rhs(active_set, add_idx)
        self.update_dual_ineq_final(active_set)
        self.stats['Iterations'], self.stats["Converged"] = k, num_violated <= 0
        sol['x'] = self.primal
        sol['y'] = self.dual_eq
        sol['z'] = self.dual_ineq_final
        return sol


class NasoqCG(Nasoq):
    def __init__(self, H, q, A, b, C, d, config=NasoqConfig()):
        super().__init__(H, q, A, b, C, d, config)
        self.stats['Solver Name'] = "Nasoq-CG"
        self.stats['Preconditioner Time (sec)'] = 0

    def get_descent(self, KKT, b):
        # Preconditioner setup (timed separately)
        prec_start = time.time()
        try:
            factors = ss.spilu(KKT.tocsc(), fill_factor=self.config.fill_factor)
        except Exception as e:
            logger.error("Error in factorization: %s", e)
            return None
        L_sp = remove_below_threshold(factors.L, self.config.sparsification_threshold)
        U_sp = remove_below_threshold(factors.U, self.config.sparsification_threshold)
        M_x_my = lambda x: solve_prec(x, L_sp, U_sp, factors.perm_r, factors.perm_c)
        M_my = ss.LinearOperator((KKT.shape[0], KKT.shape[1]), M_x_my)
        self.stats['Preconditioner Time (sec)'] += time.time() - prec_start
        
        # Linear solver (timed separately)
        solve_start = time.time()
        x, ret_val = ss.cg(KKT.tocsr(), b, rtol=self.config.tol, maxiter=self.config.linear_solve_max_iter, M=M_my)
        self.stats['Linear Solver Time (sec)'] += time.time() - solve_start
        
        self.stats['Memory Usage (bytes)'] = np.max([self.stats['Memory Usage (bytes)'], L_sp.nnz * 8])
        return x


class NasoqCGDiagonal(Nasoq):
    def __init__(self, H, q, A, b, C, d, config=NasoqConfig()):
        super().__init__(H, q, A, b, C, d, config)
        self.stats['Solver Name'] = "Nasoq-CG-Diagonal"

    def get_descent(self, KKT, b):
        KKT = KKT + sp.diags(np.ones(KKT.shape[0]) * self.config.diag_perturb, 0)
        start_time = time.time()
        x, max_iters = ss.cg(KKT, b, rtol=self.config.tol, maxiter=self.config.linear_solve_max_iter)
        elapsed_time = time.time() - start_time
        self.stats['Linear Solver Time (sec)'] += elapsed_time
        self.stats['Memory Usage (bytes)'] = np.max([self.stats['Memory Usage (bytes)'], KKT.shape[0] * 8])
        return x


class NasoqGMRES(Nasoq):
    def __init__(self, H, q, A, b, C, d, config=NasoqConfig()):
        super().__init__(H, q, A, b, C, d, config)
        self.stats['Solver Name'] = "Nasoq-GMRES"
        self.stats['Preconditioner Time (sec)'] = 0

    def get_descent(self, KKT, b):
        # Preconditioner setup (timed separately)
        prec_start = time.time()
        try:
            factors = ss.spilu(KKT.tocsc(), fill_factor=self.config.fill_factor)
        except Exception as e:
            logger.error("Error in factorization: %s", e)
            return None
        L_sp = remove_below_threshold(factors.L, self.config.sparsification_threshold)
        U_sp = remove_below_threshold(factors.U, self.config.sparsification_threshold)
        M_x_my = lambda x: solve_prec(x, L_sp, U_sp, factors.perm_r, factors.perm_c)
        M_my = ss.LinearOperator((KKT.shape[0], KKT.shape[1]), M_x_my)
        self.stats['Preconditioner Time (sec)'] += time.time() - prec_start
        
        # Linear solver (timed separately)
        solve_start = time.time()
        x, ret_val = ss.gmres(KKT.tocsr(), b, rtol=self.config.tol, maxiter=self.config.linear_solve_max_iter, M=M_my)
        self.stats['Linear Solver Time (sec)'] += time.time() - solve_start
        
        self.stats['Memory Usage (bytes)'] = np.max([self.stats['Memory Usage (bytes)'], L_sp.nnz * 8])
        return x


class NasoqGMRESDiagonal(Nasoq):
    def __init__(self, H, q, A, b, C, d, config=NasoqConfig()):
        super().__init__(H, q, A, b, C, d, config)
        self.stats['Solver Name'] = "Nasoq-GMRES-Diagonal"

    def get_descent(self, KKT, b):
        KKT = KKT + sp.diags(np.ones(KKT.shape[0]) * self.config.diag_perturb, 0)
        start_time = time.time()
        x, max_iters = ss.gmres(KKT, b, rtol=self.config.tol, maxiter=self.config.linear_solve_max_iter)
        elapsed_time = time.time() - start_time
        self.stats['Linear Solver Time (sec)'] += elapsed_time
        self.stats['Memory Usage (bytes)'] = np.max([self.stats['Memory Usage (bytes)'], KKT.shape[0] * 8])
        return x
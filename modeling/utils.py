
import numpy as np
import scipy.sparse as sp


# creates a KKT from CSR matrices
def make_sparse_kkt(Q, A, C):
    """
    Create a sparse KKT matrix from the matrices Q, A, and C.

    Args:
        Q: A scipy sparse matrix in CSR format.
        A: A scipy sparse matrix in CSR format.
        C: A scipy sparse matrix in CSR format.

    Returns:
        A scipy sparse matrix in CSR format representing the KKT matrix.
    """
    # get the size of the matrices
    if C is None:
        C = sp.csr_matrix((0, Q.shape[0]))
    if A is None:
        A = sp.csr_matrix((0, Q.shape[0]))
    # create the KKT matrix
    KKT = sp.bmat([[Q, A.T, C.T], [A, None, None], [C, None, None]], format='csr')
    return KKT


def constraint_satisfaction(A, b, primal, threshold=1e-6):
    """
    Compute the constraint satisfaction error for the given primal solution.

    Args:
        A: A scipy sparse matrix in CSR format.
        b: A numpy array representing the right-hand side vector.
        primal: A numpy array representing the primal solution.

    Returns:
        The constraint satisfaction error.
        The index of the most violated constraint.
        The number of violated constraints.
    """
    if A is None or A.shape[0] == 0:
        return 0, 0, 0
    # compute the residual
    residual = A.dot(primal).reshape((A.shape[0], 1)) - b

    # compute the error
    error = np.linalg.norm(residual)
    # the most positive residual
    idx = np.argmax(residual)
    # find where residual is greater than threshold
    num_violated = len(np.where(residual.flatten()>threshold)[0])

    return error, idx, num_violated


# takes row index sets and create a sparse matrix from rows of A
def gather_matrix(A, b, W):
    """
    Gather rows from a matrix A based on the row index sets W.

    Args:
        A: A scipy sparse matrix in CSR format.
        b: A numpy array representing the right-hand side vector.
        W: A numpy array representing the row index sets.

    Returns:
        A scipy sparse matrix in CSR format containing the gathered rows.
    """
    if A is None or A.shape[0] == 0:
        return None, None
    # get the number of rows
    m, n = A.shape
    # create the row and column indices
    list_rows = []
    for row_idx in W:
        if row_idx >= m:
            raise ValueError("Row index out of bounds.")
        row_mat = A[row_idx, :]
        list_rows.append(row_mat)
    gathered = sp.vstack(list_rows)
    gathered_rhs = b[W]
    return gathered.tocsr(), gathered_rhs


# get a row k from sparse matrix A and return it as a dense vector
def get_row(A, d, k):
    """
    Get a row k from a sparse matrix A and return it as a dense vector.

    Args:
        A: A scipy sparse matrix in CSR format.
        k: An integer representing the row index.

    Returns:
        A numpy array representing the row.
    """
    slice_A = A.getrow(k).toarray().ravel()
    slice_d = d[k]
    return slice_A, slice_d


# compute kkt conditions
def kkt_conditions(primal, dual_eq, dual_ineq, H, q, A, b, C, d, norm_type=np.inf):
    """
    Compute the KKT conditions for the given primal and dual solutions.

    Args:
        primal: A numpy array representing the primal solution.
        dual_eq: A numpy array representing the dual solution for the equality constraints.
        dual_ineq: A numpy array representing the dual solution for the inequality constraints.
        H: A scipy sparse matrix in CSR format.
        q: A numpy array representing the linear term of the objective function.
        A: A scipy sparse matrix in CSR format.
        b: A numpy array representing the right-hand side vector of the equality constraints.
        C: A scipy sparse matrix in CSR format.
        d: A numpy array representing the right-hand side vector of the inequality constraints.

    Returns:
        A dictionary containing the KKT conditions.
    """
    # if A is None, convert it to a zero matrix
    if A is None:
        A = sp.csr_matrix((0, H.shape[0]))
        b = np.zeros((0, 1))
    if C is None:
        C = sp.csr_matrix((0, H.shape[0]))
        d = np.zeros((0, 1))
    # compute the stationarity
    stationarity = H.dot(primal) + A.T.dot(dual_eq) + C.T.dot(dual_ineq) + q
    stationarity_norm = np.linalg.norm(stationarity, ord=norm_type)
    # dual_eq residual
    dual_eq_residual = A.dot(primal) - b
    # dual_ineq residual
    ineq_residual = C.dot(primal) - d
    dual_ineq_residual = np.maximum(ineq_residual.flatten(), np.zeros((C.shape[0], 1)).flatten())

    # primal feasibility
    primal_feasibility = np.linalg.norm(np.concatenate([dual_eq_residual.flatten(), dual_ineq_residual.flatten()]), ord=norm_type)
    # complementarity
    complementarity_norm = np.linalg.norm(ineq_residual.T.dot(dual_ineq), ord=norm_type)
    # non-negativity
    if C.shape[0] == 0:
        non_negativity_norm = 0
    else:
        non_negativity_norm = np.linalg.norm(np.minimum(dual_ineq, np.zeros((C.shape[0], 1))), ord=norm_type)
    kkt_cond_dict = {"stationarity": stationarity_norm, "primal_feasibility": primal_feasibility,
                     "complementarity": complementarity_norm, "non_negativity": non_negativity_norm}
    return kkt_cond_dict


def remove_below_threshold(matrix, threshold):
    """
    Remove the below threshold values from the matrix except diagonals.
    :param matrix:
    :param threshold:
    :return:
    """
    if threshold == np.inf:
        return matrix
    matrix = matrix.tolil()
    rows, cols = matrix.nonzero()
    for row, col in zip(rows, cols):
        if row != col and np.abs(matrix[row, col]) < threshold:
            matrix[row, col] = 0
    matrix = matrix.tocsc()
    matrix.eliminate_zeros()
    return matrix

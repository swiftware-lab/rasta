#pragma once
#include <Eigen/Sparse>
#include <Eigen/Dense>


class CudaCSRSpMV {
public:
    explicit CudaCSRSpMV(const Eigen::SparseMatrix<double, Eigen::RowMajor>& KKT);
    ~CudaCSRSpMV();

    CudaCSRSpMV(const CudaCSRSpMV&)            = delete;
    CudaCSRSpMV& operator=(const CudaCSRSpMV&) = delete;

    // y = KKT * x. Transfers x up and y down; KKT stays resident.
    void multiply(const Eigen::VectorXd& x, Eigen::VectorXd& y);

private:
    int     n_   = 0;
    int     nnz_ = 0;
    int*    d_rowptr_ = nullptr;
    int*    d_colind_ = nullptr;
    double* d_vals_   = nullptr;
    double* d_x_      = nullptr;
    double* d_y_      = nullptr;
};
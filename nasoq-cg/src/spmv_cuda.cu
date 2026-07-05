#include "spmv_cuda.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>

#define CUDA_CHECK(call) do {                                        \
    cudaError_t err = (call);                                        \
    if (err != cudaSuccess)                                          \
        throw std::runtime_error(std::string("CUDA error: ") +      \
                                 cudaGetErrorString(err));           \
} while (0)


__global__ void csr_spmv_vector(int n,
                                 const int* __restrict__ rowptr,
                                 const int* __restrict__ colind,
                                 const double* __restrict__ vals,
                                 const double* __restrict__ x,
                                 double* __restrict__ y) {
    const int warp_id  = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane     = threadIdx.x & 31;
    if (warp_id >= n) return;

    const int row_start = rowptr[warp_id];
    const int row_end   = rowptr[warp_id + 1];

    double sum = 0.0;
    for (int k = row_start + lane; k < row_end; k += 32)
        sum += vals[k] * x[colind[k]];

    // Warp reduce
    for (int off = 16; off > 0; off >>= 1)
        sum += __shfl_down_sync(0xffffffff, sum, off);

    if (lane == 0) y[warp_id] = sum;
}

CudaCSRSpMV::CudaCSRSpMV(const Eigen::SparseMatrix<double, Eigen::RowMajor>& KKT) {
    n_   = static_cast<int>(KKT.rows());
    nnz_ = static_cast<int>(KKT.nonZeros());

    CUDA_CHECK(cudaMalloc(&d_rowptr_, (n_ + 1) * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_colind_, nnz_     * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&d_vals_,   nnz_     * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_x_,      n_       * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&d_y_,      n_       * sizeof(double)));

    CUDA_CHECK(cudaMemcpy(d_rowptr_, KKT.outerIndexPtr(), (n_ + 1) * sizeof(int),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_colind_, KKT.innerIndexPtr(),  nnz_    * sizeof(int),    cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_vals_,   KKT.valuePtr(),        nnz_    * sizeof(double), cudaMemcpyHostToDevice));
}

CudaCSRSpMV::~CudaCSRSpMV() {
    cudaFree(d_rowptr_); cudaFree(d_colind_); cudaFree(d_vals_);
    cudaFree(d_x_);      cudaFree(d_y_);
}

void CudaCSRSpMV::multiply(const Eigen::VectorXd& x, Eigen::VectorXd& y) {
    if (y.size() != n_) y.resize(n_);

    CUDA_CHECK(cudaMemcpy(d_x_, x.data(), n_ * sizeof(double), cudaMemcpyHostToDevice));

    const int warps_per_block = 8;                
    const int threads         = warps_per_block * 32;
    const int blocks          = (n_ + warps_per_block - 1) / warps_per_block;
    csr_spmv_vector<<<blocks, threads>>>(n_, d_rowptr_, d_colind_, d_vals_, d_x_, d_y_);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpy(y.data(), d_y_, n_ * sizeof(double), cudaMemcpyDeviceToHost));
}
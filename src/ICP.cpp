//
// Created by xuy280 on 1/19/26.
//
#include <cstdio>
#include <vector>
#include <array>
#include <string>
#include <fstream>
#include <stdexcept>
//#include <sstream>
#include <limits>
#include <unordered_set>
#include <utility>
//#include <stdexcept>

//sudo apt install libeigen3-dev
#include <Eigen/Dense>

#include "ICP.h"
#include "ICP_helper.h"

using Matrix2 = std::array<std::array<double, 2>, 2>;


// return the Nearest Neighbor indexes as a vector, each points in P has only 1 NN in Q
std::vector<int> NN_Naive(const PointArray& P, const PointArray& Q) {
    int p_size = P.x.size();
    int q_size = Q.x.size();

    std::vector<int> corr(p_size, -1);

    for (int i = 0; i < p_size; ++i) {
        double px = P.x[i];
        double py = P.y[i];

        double min_dist = std::numeric_limits<double>::max(); // max of double
        int chosen_idx = -1;

        for (int j = 0; j < q_size; j++) {
            double dx = Q.x[j] - px;
            double dy = Q.y[j] - py;
            double dist = dx * dx + dy * dy;

            if (dist < min_dist) {
                min_dist = dist;
                chosen_idx = j;
            }
        }

        corr[i] = chosen_idx;
    }

    return corr;
}

// return 1. center: [x,y] 2. shifted PointArray
std::pair<std::array<double, 2>, PointArray> center_data(const PointArray& data,const std::vector<int>& exclude_indices) {
    if (data.x.size() != data.y.size()) {
        throw std::runtime_error("PointArray x/y size mismatch");
    }

    const int n = static_cast<int>(data.x.size());

    std::unordered_set<int> exclude;
    exclude.reserve(exclude_indices.size());
    for (int idx : exclude_indices) {
        exclude.insert(idx);
    }

    double sum_x = 0.0;
    double sum_y = 0.0;
    int count = 0;

    for (int i = 0; i < n; ++i) {
        if (exclude.count(i)) continue;
        sum_x += data.x[i];
        sum_y += data.y[i];
        ++count;
    }

    if (count == 0) {
        throw std::runtime_error("All points excluded, cannot compute center");
    }

    double cx = sum_x / count;
    double cy = sum_y / count;

    PointArray centered;
    centered.x.resize(n);
    centered.y.resize(n);

    for (int i = 0; i < n; ++i) {
        centered.x[i] = data.x[i] - cx;
        centered.y[i] = data.y[i] - cy;
    }

    return { {cx, cy}, std::move(centered) };
}

// return cross-covariance matrix, exclude indices
std::pair<Matrix2, std::vector<int>> compute_cross_covariance(
    const PointArray& P,
    const PointArray& Q,
    const std::vector<int>& NN,
    double threshold
) {
    if (P.x.size() != P.y.size()) throw std::runtime_error("P x/y size mismatch");
    if (Q.x.size() != Q.y.size()) throw std::runtime_error("Q x/y size mismatch");
    if (Q.x.size() != P.x.size()) throw std::runtime_error("P/Q x size mismatch");
    if (Q.y.size() != P.y.size()) throw std::runtime_error("P/Q y size mismatch");

    Matrix2 cov{{ {{0.0,0.0}}, {{0.0,0.0}} }};
    std::vector<int> exclude_indices;

    for (int i=0; i<P.x.size(); ++i) {
        double px = P.x[i], py = P.y[i];
        double qx = Q.x[NN[i]], qy = Q.y[NN[i]];

        double dx = px - qx;
        double dy = py - qy;

        double weight = kernel(threshold, dx, dy);

        if (weight < 0.01) {
            printf("below threshold\n");
            exclude_indices.push_back(i);
        }
        cov[0][0] += weight * (qx * px);
        cov[0][1] += weight * (qx * py);
        cov[1][0] += weight * (qy * px);
        cov[1][1] += weight * (qy * py);
    }

    return {cov, exclude_indices};
}

//return U S V_T
std::tuple<Matrix2, Matrix2, Matrix2> SVD(const Matrix2& cov) {
    // Matrix2 -> Eigen
    Eigen::Matrix2d C;
    C << cov[0][0], cov[0][1],
         cov[1][0], cov[1][1];

    Eigen::JacobiSVD<Eigen::Matrix2d> svd(C,Eigen::ComputeFullU | Eigen::ComputeFullV);
    Eigen::Matrix2d Ue = svd.matrixU();          // U
    Eigen::Vector2d Se = svd.singularValues();   // S
    Eigen::Matrix2d VTe = svd.matrixV().transpose(); // V^T

    Eigen::Matrix2d Se_mat = Eigen::Matrix2d::Zero();
    Se_mat(0,0) = Se(0);
    Se_mat(1,1) = Se(1);

    // Eigen -> Matrix2
    Matrix2 U {{
        {{Ue(0,0), Ue(0,1)}},
        {{Ue(1,0), Ue(1,1)}}
    }};

    Matrix2 S {{
        {{Se_mat(0,0), Se_mat(0,1)}},
        {{Se_mat(1,0), Se_mat(1,1)}}
    }};

    Matrix2 V_T {{
        {{VTe(0,0), VTe(0,1)}},
        {{VTe(1,0), VTe(1,1)}}
    }};

    return {U, S, V_T};
}

// return R (2x2 matrix) and t (amount of shift in x and y axis)
std::pair<Matrix2, std::array<double,2>> R_t(
    const Matrix2& U, const Matrix2& V_T,
    const std::array<double, 2>& center_P,
    const std::array<double, 2>& center_Q) {

    // R = U * V^T
    Matrix2 R = GEMM2(U, V_T);

    // avoid (det(R) < 0）
    double detR =
        R[0][0] * R[1][1] -
        R[0][1] * R[1][0];

    if (detR < 0) {
        // flip last column of U
        Matrix2 U_fix = U;
        U_fix[0][1] *= -1;
        U_fix[1][1] *= -1;
        R = GEMM2(U_fix, V_T);
    }

    // t = center_Q - R * center_P
    auto Rp = GEMV2(R, center_P);

    std::array<double, 2> t = {
        center_Q[0] - Rp[0],
        center_Q[1] - Rp[1]
    };

    return {R, t};
}

PointArray R_t_correction(const PointArray& P, const Matrix2& R, const std::array<double, 2>& t) {
    PointArray P_out;
    const int n = P.x.size();

    P_out.x.resize(n);
    P_out.y.resize(n);

    for (int i = 0; i < n; ++i) {
        double px = P.x[i];
        double py = P.y[i];

        // R * p
        double rx = R[0][0] * px + R[0][1] * py;
        double ry = R[1][0] * px + R[1][1] * py;

        // + t
        P_out.x[i] = rx + t[0];
        P_out.y[i] = ry + t[1];
    }

    return P_out;
}





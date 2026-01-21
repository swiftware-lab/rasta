//
// Created by xuy280 on 1/19/26.
//

#ifndef CPS_COMPILER_ICP_H
#define CPS_COMPILER_ICP_H

#include <vector>
#include <string>
#include "ICP_helper.h"

using Matrix2 = std::array<std::array<double, 2>, 2>;




std::vector<int> NN_Naive(const PointArray& P, const PointArray& Q);
std::pair<std::array<double, 2>, PointArray> center_data(const PointArray& data,const std::vector<int>& exclude_indices = {});
std::pair<Matrix2, std::vector<int>> compute_cross_covariance(
    const PointArray& P,
    const PointArray& Q,
    const std::vector<int>& NN,
    double threshold
);
std::tuple<Matrix2, Matrix2, Matrix2> SVD(const Matrix2& cov);
std::pair<Matrix2, std::array<double,2>> R_t(
    const Matrix2& U, const Matrix2& V_T,
    const std::array<double, 2>& center_P,
    const std::array<double, 2>& center_Q);

PointArray R_t_correction(const PointArray& P, const Matrix2& R, const std::array<double, 2>& t);

#endif //CPS_COMPILER_ICP_H

//
// Created by xuy280 on 1/20/26.
//

#ifndef CPS_COMPILER_ICP_HELPER_H
#define CPS_COMPILER_ICP_HELPER_H



#include <vector>
#include <string>
#include <functional>
using Matrix2 = std::array<std::array<double, 2>, 2>;

struct PointArray{
    std::vector<double> x, y;
};

PointArray manual(const std::vector<double>& PC_x, const std::vector<double>& PC_y);
PointArray read_from_csv(const std::string& filename);
int get_point_array_size(PointArray p);
void print_point_array(PointArray p);
double kernel(double threshold, double dx, double dy);
Matrix2 GEMM2(const Matrix2& A, const Matrix2& B);
std::array<double, 2> GEMV2(const Matrix2& A, const std::array<double, 2>& v);
double PC_norm(const PointArray& P,const PointArray& Q);

#endif //CPS_COMPILER_ICP_HELPER_H



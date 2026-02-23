//
// Created by xuy280 on 1/20/26.
//

#include "../include/ICP_helper.h"
#include <cstdio>
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <sstream>
#include <cmath>
//#include "gtest/gtest.h" // assert

using Matrix2 = std::array<std::array<double, 2>, 2>;

PointArray manual(const std::vector<double>& PC_x, const std::vector<double>& PC_y) {
    PointArray points;
    for (int i=0; i<PC_x.size(); ++i) {
        points.x.push_back(PC_x[i]);
        points.y.push_back(PC_y[i]);
    }
    return points;
}

PointArray read_from_csv(const std::string& filename) {
    PointArray points;

    std::ifstream file(filename);
    if (!file.is_open()) {
        throw std::runtime_error("Cannot open file: " + filename);
    }

    std::string line;

    std::getline(file, line);

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string cell;

        double t, x, y;

        std::getline(ss, cell, ',');
        t = std::stod(cell); // not used

        std::getline(ss, cell, ',');
        x = std::stod(cell);

        std::getline(ss, cell, ',');
        y = std::stod(cell);

        points.x.push_back(x);
        points.y.push_back(y);
    }

    return points;
}

int get_point_array_size(PointArray p) {
    return p.x.size();
}

void print_point_array(PointArray p) {
    printf("Number of PointArray: %zu\n", p.x.size());

    for (size_t i = 0; i < p.x.size(); ++i) {

        printf("  PointArray[%zu] length = %zu\n", i, p.x.size());

        if (p.x.size() != p.y.size()) {
            printf("    [ERROR] x and y size mismatch!\n");
            continue;
        }

        for (size_t j = 0; j < p.x.size(); ++j) {
            printf("    (%zu): x = %.6f, y = %.6f\n",
                   j, p.x[j], p.y[j]);
        }
    }
}

// threshold in distance, distance between point and > threshold, return 0, otherwise return 1
double kernel(double threshold, double dx, double dy) {
    double norm = std::sqrt(dx * dx + dy * dy);
    return (norm < threshold) ? 1.0 : 0.0;
}


Matrix2 GEMM2(const Matrix2& A, const Matrix2& B) {
    Matrix2 C {{
        {{0.0, 0.0}},
        {{0.0, 0.0}}
    }};

    for (int i = 0; i < 2; ++i)
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < 2; ++k)
                C[i][j] += A[i][k] * B[k][j];

    return C;
}

std::array<double, 2> GEMV2(const Matrix2& A, const std::array<double, 2>& v) {
    return {
        A[0][0] * v[0] + A[0][1] * v[1],
        A[1][0] * v[0] + A[1][1] * v[1]
    };
}

double PC_norm(const PointArray& P,const PointArray& Q) {
    double sum_sq = 0.0;
    const int n = static_cast<int>(P.x.size());

    for (int i = 0; i < n; ++i) {
        double dx = P.x[i] - Q.x[i];
        double dy = P.y[i] - Q.y[i];
        sum_sq += dx * dx + dy * dy;
    }

    return std::sqrt(sum_sq);
}
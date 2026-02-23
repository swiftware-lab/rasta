//
// Created by xuy280 on 1/19/26.
//

#include "gtest/gtest.h"
#include <cstdio>
#include <vector>
#include <string>
#include <cmath>
#include <numbers>
#include <filesystem>
#include <iostream>
#include <Eigen/Dense>

#include "ICP_helper.h"
#include "ICP.h"


//FAIL() << "This is a fail";

namespace constants {
    constexpr double pi = 3.14159265358979323846;
}

//same data used in: https://nbviewer.org/github/niosus/notebooks/blob/master/icp.ipynb
std::pair<PointArray, PointArray> generate_simple_data() {
    double angle = constants::pi/ 4.0;

    double c = std::cos(angle);
    double s = std::sin(angle);

    // R_true = [[cos, -sin],
    //           [sin,  cos]]
    double R00 = c,  R01 = -s;
    double R10 = s,  R11 =  c;

    // t_true = [[-2],
    //           [ 5]]
    double tx = -2.0;
    double ty =  5.0;

    // --- Generate data as a list of 2d points ---
    int num_points = 30;

    PointArray Q; // true_data
    Q.x.resize(num_points);
    Q.y.resize(num_points);

    for (int i = 0; i < num_points; ++i) {
        Q.x[i] = static_cast<double>(i); // range(0, num_points)
        Q.y[i] = 0.2 * Q.x[i] * std::sin(0.5 * Q.x[i]);
    }

    // --- Move the data: P = R_true.dot(Q) + t_true ---
    PointArray P; // moved_data
    P.x.resize(num_points);
    P.y.resize(num_points);

    for (int i = 0; i < num_points; ++i) {
        double x = Q.x[i];
        double y = Q.y[i];

        // R * [x; y]
        double rx = R00 * x + R01 * y;
        double ry = R10 * x + R11 * y;

        // + t
        P.x[i] = rx + tx;
        P.y[i] = ry + ty;
    }
    return {P, Q};
}


TEST(Manually_Input, Construction) {
    std::vector<double> PC_x = {1.0, 2.0, 5.0, 6.0};
    std::vector<double> PC_y = {999.9, 2.5, 2.0, 12.0};

    PointArray PC = manual(PC_x, PC_y);

    assert(PC.x.size() == 4);
    assert(PC.y.size() == 4);

    for (int i = 0; i < PC.x.size(); i++) {
        //printf("PC pair, PC.x: %f PC.y:%f\n",PC.x[i], PC.y[i]);
    }
}

TEST(ReadFromCSV, DebugPath) {
    //std::cout << "CWD = " << std::filesystem::current_path() << "\n";
}

TEST(Are_2_csv_diff, CSV_Read) {
    PointArray P1 = read_from_csv("../../data/linear_wall_P.csv");
    PointArray Q1 = read_from_csv("../../data/linear_wall_Q.csv");
    int size_P1 = get_point_array_size(P1);
    int size_Q1 = get_point_array_size(Q1);

    PointArray P2 = read_from_csv("../../data/random_wall_P.csv");
    PointArray Q2 = read_from_csv("../../data/random_wall_Q.csv");
    int size_P2 = get_point_array_size(P2);
    int size_Q2 = get_point_array_size(Q2);

    PointArray P3 = read_from_csv("../../data/semicircle_P.csv");
    PointArray Q3 = read_from_csv("../../data/semicircle_Q.csv");
    int size_P3 = get_point_array_size(P3);
    int size_Q3 = get_point_array_size(Q3);

    //printf("Size for P1 = %d, Size for Q1 = %d\n", size_P1, size_Q1);
    if (size_P1 != size_Q1) {
        FAIL() << "two PCs not have the same length";
    }
    //printf("Size for P2 = %d, Size for Q2 = %d\n", size_P2, size_Q2);
    if (size_P2 != size_Q2) {
        FAIL() << "two PCs not have the same length";
    }
    //printf("Size for P3 = %d, Size for Q3 = %d\n", size_P3, size_Q3);
    if (size_P3 != size_Q3) {
        FAIL() << "two PCs not have the same length";
    }
}

TEST(NN_Navie, NN_Test) {
    std::vector<double> PC1_x = {1.0, 2.0, 3.0};
    std::vector<double> PC1_y = {1.0, 1.0, 1.0};

    std::vector<double> PC2_x = {-1.0, 2.0, 2.0};
    std::vector<double> PC2_y = {-1.0, 0.0, 2.0};

    PointArray PC1 = manual(PC1_x, PC1_y);
    PointArray PC2 = manual(PC2_x, PC2_y);

    std::vector<int> NN = NN_Naive(PC2, PC1);

    assert(NN.size() == get_point_array_size(PC1));
    assert(NN.size() == get_point_array_size(PC2));

    printf("\nNN size is: %lu\n", NN.size());
    printf("NN order is:");
    for (int i : NN) {
        printf("%d ",i);
    }
}

TEST(NN_Navie_on_csv, NN_Test) {
    PointArray P1 = read_from_csv("../../data/linear_wall_P.csv");
    PointArray Q1 = read_from_csv("../../data/linear_wall_Q.csv");
    std::vector<int> NN = NN_Naive(P1, Q1);

    assert(NN.size() == get_point_array_size(P1));
    assert(NN.size() == get_point_array_size(Q1));

    printf("\nNN size is: %lu\n", NN.size());
    printf("NN order is:");
    for (int i : NN) {
        printf("%d ",i);
    }
}

TEST(Center_move, Center_Test) {
    std::vector<double> PC1_x = {1.0, 2.0, 3.0};
    std::vector<double> PC1_y = {1.0, 1.0, 1.0};

    std::vector<double> PC2_x = {-3.0, -2.0, -1.0};
    std::vector<double> PC2_y = {1.0, 1.0, 1.0};

    PointArray PC1 = manual(PC1_x, PC1_y);
    PointArray PC2 = manual(PC2_x, PC2_y);

    std::vector<int> exclude_indices= {};

    auto [center1, shifted_PC1] = center_data(PC1,exclude_indices);
    auto [center2, shifted_PC2] = center_data(PC2,exclude_indices);

    printf("\ncenter1 is: x=%f, y=%f\n", center1[0], center1[1]);
    printf("center2 is: x=%f, y=%f\n", center2[0], center2[1]);

    for (int i=0; i<PC1.x.size(); i++) {
        printf("PC1 index:%d, x=%f, y=%f\n", i, shifted_PC1.x[i], shifted_PC1.y[i]);
    }
    for (int i=0; i<PC2.x.size(); i++) {
        printf("PC2 index:%d, x=%f, y=%f\n", i, shifted_PC2.x[i], shifted_PC2.y[i]);
    }
}


TEST(Cross_Covariance_Matrix, Cross_Covariance_Test) {
    auto [P, Q] = generate_simple_data();

    std::vector<int> exclude_indices= {};

    auto [center1, shifted_P] = center_data(P,exclude_indices);
    auto [center2, shifted_Q] = center_data(Q,exclude_indices);
    // printf("\n\n");
    // printf("center1 is: x=%f, y=%f\n", center1[0], center1[1]);
    // printf("center2 is: x=%f, y=%f\n", center2[0], center2[1]);

    assert(shifted_P.x.size() == shifted_Q.x.size());
    assert(shifted_P.y.size() == shifted_Q.y.size());

    // for (int i=0; i<shifted_P.x.size(); i++) {
    //     printf("[%f, %f]\n", shifted_P.x[i], shifted_P.y[i]);
    // }
    // printf("\n\n");
    // for (int i=0; i<shifted_P.x.size(); i++) {
    //     printf("[%f, %f]\n", shifted_Q.x[i], shifted_Q.y[i]);
    // }

    std::vector<int> NN = NN_Naive(shifted_P, shifted_Q);
    assert(NN.size() == P.x.size());

    // printf("\n\nNN check\n");
    // for (int i=0; i<num_points; ++i) {
    //     printf("%d ",NN[i]);
    // }

    auto [cov, exclude] = compute_cross_covariance(shifted_P, shifted_Q, NN, 1000.0);

    printf("\ncov is:\n");
    for (int i=0; i<2;i++) {
        for (int j=0; j<2;j++) {
            printf("%f ",cov[i][j]);
        }
    }
}


TEST(SVD, SVD_Test) {
    auto [P, Q] = generate_simple_data();

    std::vector<int> exclude_indices= {};

    auto [center1, shifted_P] = center_data(P,exclude_indices);
    auto [center2, shifted_Q] = center_data(Q,exclude_indices);
    std::vector<int> NN = NN_Naive(shifted_P, shifted_Q);
    auto [cov, exclude] = compute_cross_covariance(shifted_P, shifted_Q, NN, 1000.0);
    auto[U, S, V_T] = SVD(cov);
    printf("\nS matrix: %f, %f, %f, %f \n", S[0][0], S[0][1], S[1][0], S[1][1]);
}

TEST(R_T, SVD_Test) {
    auto [P, Q] = generate_simple_data();

    std::vector<int> exclude_indices= {};

    auto [center1, shifted_P] = center_data(P,exclude_indices);
    auto [center2, shifted_Q] = center_data(Q,exclude_indices);
    std::vector<int> NN = NN_Naive(shifted_P, shifted_Q);
    auto [cov, exclude] = compute_cross_covariance(shifted_P, shifted_Q, NN, 1000.0);
    auto[U, S, V_T] = SVD(cov);

    auto[R,t] = R_t(U,V_T,center1,center2);

    printf("\nR: %f, %f, %f, %f\n", R[0][0], R[0][1], R[1][0], R[1][1]);
    printf("t: %f, %f\n", t[0], t[1]);
}

TEST(Single_Iteration, Genearl_Test) {
    auto [P, Q] = generate_simple_data();

    std::vector<int> exclude_indices= {};

    auto [center1, shifted_P] = center_data(P,exclude_indices);
    auto [center2, shifted_Q] = center_data(Q,exclude_indices);
    std::vector<int> NN = NN_Naive(shifted_P, shifted_Q);
    auto [cov, exclude] = compute_cross_covariance(shifted_P, shifted_Q, NN, 100.0);
    auto[U, S, V_T] = SVD(cov);

    auto[R,t] = R_t(U,V_T,center1,center2);

    PointArray P_corrected = R_t_correction(P, R, t);

    double norm_old = PC_norm(shifted_P,shifted_Q);
    double norm_new = PC_norm(P_corrected, Q);
    printf("\nOld norm is: %f\n", norm_old);
    printf("New norm is: %f\n", norm_new);
}

TEST(Iterative, General_Test) {
    int iteration = 10;
    auto [P, Q] = generate_simple_data();
    std::vector<int> exclude_indices= {};
    std::vector<double> norm= {};

    auto [center2, shifted_Q] = center_data(Q,exclude_indices);
    auto P_copy = P;

    for (int i=0; i<iteration; i++) {
        auto [center1, shifted_P] = center_data(P_copy,exclude_indices);
        std::vector<int> NN = NN_Naive(shifted_P, shifted_Q);
        if (i==0) {
            norm.push_back(PC_norm(shifted_P,shifted_Q));
        }
        auto [cov, exclude] = compute_cross_covariance(shifted_P, shifted_Q, NN, 100.0);
        exclude_indices= exclude;
        auto[U, S, V_T] = SVD(cov);
        auto[R,t] = R_t(U,V_T,center1,center2);
        P_copy = R_t_correction(P_copy, R, t);
        norm.push_back(PC_norm(P_copy, Q));
    }

    printf("\n");
    for (int i=0; i<iteration; i++) {
        printf("Iterative norm is: %.15f\n", norm[i]);
    }

}




int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
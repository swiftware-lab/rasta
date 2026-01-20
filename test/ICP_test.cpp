//
// Created by xuy280 on 1/19/26.
//

#include "gtest/gtest.h"
#include <cstdio>
#include <vector>
#include <string>

#include "ICP_helper.h"
#include "ICP.h"

#include <filesystem>
#include <iostream>


TEST(Manually_Input, Construction) {
    std::vector<double> PC_x = {1.0, 2.0, 5.0, 6.0};
    std::vector<double> PC_y = {999.9, 2.5, 2.0, 12.0};

    PointArray PC = manual(PC_x, PC_y);

    assert(PC.x.size() == 4);
    assert(PC.y.size() == 4);

    for (int i = 0; i < PC.x.size(); i++) {
        printf("PC pair, PC.x: %f PC.y:%f\n",PC.x[i], PC.y[i]);
    }
}



TEST(ReadFromCSV, DebugPath) {
    std::cout << "CWD = " << std::filesystem::current_path() << "\n";
}

//FAIL() << "This is a fail";

TEST(Are_2_csv_diff, CSV_Read) {
    PointArray P1 = read_from_csv("../../data/linear_wall_noisy_1.csv");
    PointArray Q1 = read_from_csv("../../data/linear_wall_noisy_2.csv");
    int size_P1 = get_point_array_size(P1);
    int size_Q1 = get_point_array_size(Q1);

    PointArray P2 = read_from_csv("../../data/random_wall_noisy_1.csv");
    PointArray Q2 = read_from_csv("../../data/random_wall_noisy_2.csv");
    int size_P2 = get_point_array_size(P2);
    int size_Q2 = get_point_array_size(Q2);

    PointArray P3 = read_from_csv("../../data/semicircle_noisy_1.csv");
    PointArray Q3 = read_from_csv("../../data/semicircle_noisy_2.csv");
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




int main(int argc, char **argv) {
    ::testing::InitGoogleTest(&argc, argv);
    return RUN_ALL_TESTS();
}
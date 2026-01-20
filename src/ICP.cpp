//
// Created by xuy280 on 1/19/26.
//
#include <cstdio>
#include <vector>
#include <string>
#include <fstream>
#include <stdexcept>
#include <sstream>
#include <limits>


#include "ICP.h"
#include "ICP_helper.h"





std::vector<int> NN_Naive(const PointArray& P, const PointArray& Q) {
    int p_size = P.x.size();
    int q_size = Q.x.size();

    std::vector<int> corr(p_size, -1);

    for (int i = 0; i < p_size; ++i) {
        double px = P.x[i];
        double py = P.y[i];

        double min_dist = std::numeric_limits<double>::max(); // max of double
        int chosen_idx = -1;

        for (int j = 0; j < q_size; ++j) {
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


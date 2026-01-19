//
// Created by xuy280 on 1/19/26.
//

#ifndef CPS_COMPILER_ICP_H
#define CPS_COMPILER_ICP_H

#include <vector>
#include <string>

struct PointArray{
    std::vector<double> x, y;
};


PointArray read_from_csv(const std::string& filename);
int get_point_array_size(PointArray p);
void print_point_array(PointArray p);



#endif //CPS_COMPILER_ICP_H

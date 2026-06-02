#ifndef NASOQCG_H
#define NASOQCG_H

#include "iostream" 
#include "chrono" 
#include <vector>
#include <unordered_map>
#include <stdexcept>
#include <cuda_runtime.h>


namespace nasoq { 
    using real_t = float; 


enum Info { 
    INFO_OPTIMAL, 
    INFO_INFEASIBLE,
    INFO_UNBOUNDED,
};

class Problem{ 
    public: 
        void set_q(const std::vector<nasoq::real_t>& q);
        void set_A_eq(const std::vector<std::vector<nasoq::real_t>>& A_eq);
        void set_b_eq(const std::vector<nasoq::real_t>& b_eq); 

        void set_lb(const std::vector<nasoq::real_t>& lb);
        void set_ub(const std::vector<nasoq::real_t>& ub);
};


class Solver{ 
    public: 
        Solver(const NasoqConfig& config); 

        void solve(const Problem& problem); 


        Info get_info() const; 
        real_t get_optimal_value() const;
        std::vector<real_t> get_solution() const;

        static constexpr real_t inf = 1e30;
};

class NasoqConfig{ 
    public: 
        float fill_factor = 0.8f; 
        float sparse_thresh = 1e-6f; 
        float tol = 1e-5f; 
        int lin_solver_max_iter = 1000;

}; 

}


#endif 


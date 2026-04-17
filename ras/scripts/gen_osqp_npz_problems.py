#!/usr/bin/env python3

import os
import sys

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_RAS_DIR = os.path.normpath(os.path.join(_SCRIPT_DIR, ".."))
_PROBLEMS_DIR = os.path.join(_RAS_DIR, "problems")

_SIDE_FILES = (
    "constants.hpp",
    "rand_prob_osqp_xbar.h",
    "rand_prob_tinympc_params.hpp",
    "rand_prob_tinympc_xbar.hpp",
)


def main() -> None:
    sys.path.insert(0, _SCRIPT_DIR)
    from gen_mpc_problem import generate_data

    configs = (
        ("prob_nx12_nu4_nh10", 12, 4, 10, 200, 123),
        ("prob_nx12_nu4_nh10_seed456", 12, 4, 10, 200, 456),
    )
    for name, nx, nu, nh, nsim, seed in configs:
        folder = os.path.join(_PROBLEMS_DIR, name)
        os.makedirs(folder, exist_ok=True)
        generate_data(nx, nu, nh, nsim, out_folder=folder, seed=seed)
        for fn in _SIDE_FILES:
            path = os.path.join(folder, fn)
            if os.path.isfile(path):
                os.remove(path)
        npz = os.path.join(folder, "rand_prob_osqp_params.npz")
        print(f"[OK] {npz} ({os.path.getsize(npz)} bytes)")


if __name__ == "__main__":
    main()

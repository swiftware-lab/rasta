
import yaml
import scipy.io as sio

# get a string of mtx file and create a matrix
import scipy.io as sio
import numpy as np
from io import StringIO


def load_smp(file_name):
    qp_data = {}
    with open(file_name) as f:
        data = yaml.load(f, Loader=yaml.FullLoader)
        #print(data)
    for key in data:
        if key == 'Description':
            qp_data['Description'] = data['Description']
        elif key == 'Fixed':
            qp_data['Fixed'] = float(data['Fixed'])
        elif key == 'Inequality':
            ineq_str = data['Inequality']
            ineq_str = ineq_str.replace('symmetric', 'general')
            ineq_mtx = sio.mmread(StringIO(ineq_str))
            qp_data['Inequality'] = ineq_mtx
        elif key == 'Equality':
            eq_str = data['Equality']
            eq_str = eq_str.replace('symmetric', 'general')
            eq_mtx = sio.mmread(StringIO(eq_str))
            qp_data['Equality'] = eq_mtx
        elif key == 'Equality bounds':
            equality_bounds = data['Equality bounds']
            eq_bounds = sio.mmread(StringIO(equality_bounds))
            qp_data['Equality bounds'] = eq_bounds
        elif key == 'Inequality u-bounds':
            inequality_upper_bound = data['Inequality u-bounds']
            ineq_ub = sio.mmread(StringIO(inequality_upper_bound))
            qp_data['Inequality u-bounds'] = ineq_ub
        elif key == 'Inequality l-bounds':
            inequality_lower_bound = data['Inequality l-bounds']
            ineq_lb = sio.mmread(StringIO(inequality_lower_bound))
            qp_data['Inequality l-bounds'] = ineq_lb
        elif key == 'Linear':
            linear_str = data['Linear']
            linear_mtx = sio.mmread(StringIO(linear_str))
            qp_data['Linear'] = linear_mtx
        elif key == 'Quadratic':
            quadratic_str = data['Quadratic']
            quadratic_mtx = sio.mmread(StringIO(quadratic_str))
            qp_data['Quadratic'] = quadratic_mtx
        else:
            print("Unknown key: ", key)
    return qp_data




# load a jason file
# file_name = '/Users/kazem/Downloads/Cube/Cube_floor40.yml'
#
# qp_data = load_smp(file_name)
# print(qp_data)
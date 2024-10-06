import sys
import numpy as np
from os.path import isfile, join, exists
from os import listdir, makedirs
from smp_format import load_smp
from utils import make_sparse_kkt



def plot_changes(dir_name):
    # dir_name = '/Users/kazem/Downloads/Mpclib/'
    # get list of yml files in the directory
    files = [f for f in listdir(dir_name) if isfile(join(dir_name, f)) and f.endswith('.yml')]
    files = sorted(files, key=lambda x: (int(x.split('_')[0].split('test')[1]), int(x.split('_')[1].split('.')[0])))
    prev_KKT, changes_list = [], []
    # files = ['test06_0.yml']
    for file_name in files:
        if int(file_name.split('_')[1].split('.')[0]) == 0:
            prev_KKT = []
        QP_data = load_smp(join(dir_name, file_name))
        H = QP_data['Quadratic']
        H = H.tocsr()
        q = QP_data['Linear']
        if 'Equality' in QP_data:
            A = QP_data['Equality']
            b = QP_data['Equality bounds']
        else:
            A = None
            b = None
        # b = QP_data['Fixed']
        if 'Inequality' in QP_data:
            C = QP_data['Inequality']
            C = C.tocsr()
            d = QP_data['Inequality u-bounds']
        else:
            C = None
            d = None
        # make kkt from matrices
        KKT = make_sparse_kkt(H, A, C)
        KKT_dense = KKT.toarray()
        # convert nnz to 1 in kkt_dense
        KKT_dense[KKT_dense != 0] = 1
        if len(prev_KKT) == 0:
            prev_KKT = KKT_dense
            changes_list.append(0)
            continue
        # get the changes
        if KKT_dense.shape != prev_KKT.shape:
            # pad the smaller matrix
            pad_rows = np.abs(KKT_dense.shape[0] - prev_KKT.shape[0])
            prev_KKT = np.pad(prev_KKT, ((0, pad_rows), (0, 0)), 'constant')
            pad_cols = np.abs(KKT_dense.shape[1] - prev_KKT.shape[1])
            prev_KKT = np.pad(prev_KKT, ((0, 0), (0, pad_cols)), 'constant')

            changes = KKT_dense - prev_KKT
            changes[changes != 0] = 1
            num_changes = np.sum(changes)
        else:
            changes = KKT_dense - prev_KKT
            changes[changes != 0] = 1
            num_changes = np.sum(changes)
        changes_list.append(num_changes)
        prev_KKT = KKT_dense
    # write the final log to a file
    return changes_list


def filter(df, **kwargs):
    bool_index = None
    for key, value in kwargs.items():
        if isinstance(value, list):
            _bool_index = df[key].isin(value)
        else:
            _bool_index = df[key] == value
        if bool_index is None:
            bool_index = _bool_index
        else:
            bool_index = bool_index & _bool_index
    return df[bool_index]


def get_time_acc_mmeory(df, solver_name):
    timing = df[df['Solver Name'] == solver_name]['Total Time (sec)']
    memory = df[df['Solver Name'] == solver_name]['Memory Usage (bytes)']
    acc = df[df['Solver Name'] == solver_name]['stationarity']
    acc_log = np.log10(acc)
    # find where acc < 1
    locs = acc_log < 2
    timing_valid = timing[locs]
    memory_valid = memory[locs]
    acc_valid = acc_log[locs]
    return timing_valid, memory_valid, acc_valid


def plot_csv_timing(panda_df):
    timing_cg_diag, memory_cg_diag, acc_cg_daig = get_time_acc_mmeory(panda_df, 'Nasoq-CG-Diagonal')

    timing_cg, memory_cg, acc_cg = get_time_acc_mmeory(panda_df, 'Nasoq-CG')

    timing_direct, memory_direct, acc_direct = get_time_acc_mmeory(panda_df, 'Nasoq-Direct')

    timing_gmres, memory_gmres, acc_gmres = get_time_acc_mmeory(panda_df, 'Nasoq-GMRES')

    timing_gmres_diag, memory_gmres_diag, acc_gmres_diag = get_time_acc_mmeory(panda_df, 'Nasoq-GMRES-Diagonal')

    timing_osqp, memory_osqp, acc_osqp = get_time_acc_mmeory(panda_df, 'OSQP')


    time_filtered, mem_filtered, acc_filtered, time_all, mem_all, acc_all \
        = concatenate_data(acc_cg, acc_cg_daig, acc_direct, acc_gmres, acc_gmres_diag, acc_osqp, memory_cg, memory_cg_diag,
                     memory_direct, memory_gmres, memory_gmres_diag, memory_osqp, timing_cg, timing_cg_diag,
                     timing_direct, timing_gmres, timing_gmres_diag, timing_osqp)

    # plot 3d acc, mem, and time
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    # ax.scatter(acc_cg, memory_cg, timing_cg, c='r', marker='o', label='CG')
    # ax.scatter(acc_cg_daig, memory_cg_diag, timing_cg_diag, c='c', marker='o', label='CG-Diagonal')
    # ax.scatter(acc_direct, memory_direct, timing_direct, c='b', marker='o', label='Direct')
    # ax.scatter(acc_gmres, memory_gmres, timing_gmres, c='g', marker='o', label='GMRES')
    # ax.scatter(acc_gmres_diag, memory_gmres_diag, timing_gmres_diag, c='y', marker='o', label='GMRES-Diagonal')
    #
    f_size = 12
    ax.scatter(mem_all,  acc_all, time_all, c='y', marker='s', label='All Configurations')
    ax.scatter(mem_filtered, acc_filtered, time_filtered,  c='k', marker='o', label='Feasible Configurations')
    ax.set_xlabel('Memory (KB)', fontsize=f_size)
    ax.set_zlabel('Time (s)', fontsize=f_size)
    ax.set_ylabel('Accuracy (log10)', fontsize=f_size)
    # make y-axis log
    #ax.set_yscale('log')
    # make a plane at x = -3, y= 30000, z = 0.05
    # xx, yy = np.meshgrid(np.linspace(-3, 1, 100), np.linspace(0, 30000, 100))
    # z = 0.05 * np.ones(xx.shape)
    # ax.plot_surface(xx, yy, z, alpha=0.5)
    # z2 = 0.0001 * np.ones(xx.shape)
    # ax.plot_surface(xx, yy, z2, alpha=0.5)

    # clip x axis to be between -20 and 1
    #ax.set_xlim([-20, 1])
    #ax.set_ylim([0, 1])
    #ax.scatter(acc_osqp, memory_osqp, timing_osqp, c='m', marker='o', label='OSQP')
    # change angle
    ax.view_init(elev=25, azim=60)
    # change order of valuse y-axis
    ax.invert_xaxis()
    ax.invert_yaxis()
    # make a plane at  x= 9, y = -3, z = 0.007
    # xx, yy = np.meshgrid(np.linspace(0, 30000, 100), np.linspace(-3, 1, 100))
    # z = 0.007 * np.ones(xx.shape)
    # ax.plot_surface(xx, yy, z, alpha=0.5)

    #ax.set_xlabel('Accuracy')
    #ax.set_ylabel('Memory')
    #ax.set_zlabel('Time')
    plt.legend()
    # save the figure
    fig.savefig('3d_plot_sspace.pdf')
    #plt.show()
    # 2d time and memory
    # plt.scatter(memory_cg, timing_cg, c='r', marker='o', label='CG')
    # plt.scatter(memory_cg_diag, timing_cg_diag, c='c', marker='o', label='CG-Diagonal')
    # plt.scatter(memory_direct, timing_direct, c='b', marker='o', label='Direct')
    # plt.scatter(memory_gmres, timing_gmres, c='g', marker='o', label='GMRES')
    # plt.scatter(memory_gmres_diag, timing_gmres_diag, c='y', marker='o', label='GMRES-Diagonal')
    # plt.legend()
    # plt.xlabel('Memory')
    # plt.ylabel('Time')
    # plt.show()
    # plt.close()

    fig = plt.figure()
    ax = fig.add_subplot(111)
    plot_ev = False
    if plot_ev == True:
        max_ev = panda_df[panda_df['Solver Name'] == 'Nasoq-Direct']['Eigenvalues Max'].reset_index(drop=True)
        min_ev = panda_df[panda_df['Solver Name'] == 'Nasoq-Direct']['Eigenvalues Min'].reset_index(drop=True)
        max_max_ev, min_min_ev = [], []
        for i in range(len(max_ev)):
            max_ev_t = conver_string_array_to_float_array([max_ev[i]])
            min_ev_t = conver_string_array_to_float_array([min_ev[i]])
            max_max_ev.append(max(max_ev_t))
            min_min_ev.append(min(min_ev_t))
        ax.plot(max_max_ev, label='Max Eigenvalue')
        ax.plot(min_min_ev, label='Min Eigenvalue')
        # remove right and top spines
        plt.gca().spines['right'].set_visible(False)
        plt.gca().spines['top'].set_visible(False)
        ax.set_xlabel('Time Steps', fontsize=20)
        ax.set_ylabel('Eigenvalues', fontsize=20)
        ax.legend(fontsize=20)
        # set x-ticks
        # ax.set_xticks(fontsize=20)
        # ax.set_yticks(fontsize=20)
        # show fig

        # set font size
        plt.xticks(fontsize=14)
        plt.yticks(fontsize=14)

        # set y-axis log scale
        #plt.yscale('log')
        # plt.legend()
        #plt.show()
        fig.savefig('eigenvalues.pdf', bbox_inches='tight')
    test = []


def conver_string_array_to_float_array(str_array):
    float_array = []
    # split from `[` to `]`
    for str in str_array:
        str = str[1:-1]
        # split from `,` to `,`
        str = str.split(',')
        for s in str:
            float_array.append(float(s))
    return float_array


def concatenate_data(acc_cg, acc_cg_daig, acc_direct, acc_gmres, acc_gmres_diag, acc_osqp, memory_cg, memory_cg_diag,
                     memory_direct, memory_gmres, memory_gmres_diag, memory_osqp, timing_cg, timing_cg_diag,
                     timing_direct, timing_gmres, timing_gmres_diag, timing_osqp):
    # concatenate all the data
    timming_all = np.concatenate(
        [timing_cg, timing_cg_diag, timing_direct, timing_gmres, timing_gmres_diag])
    memory_all = np.concatenate(
        [memory_cg, memory_cg_diag, memory_direct, memory_gmres, memory_gmres_diag])
    acc_all = np.concatenate([acc_cg, acc_cg_daig, acc_direct, acc_gmres, acc_gmres_diag])

    mem_all = memory_all / (4*1024)
    time_all = timming_all / 10

    threashold_mem = 9
    threashold_time = 0.007
    threshold_acc = -3
    # filter the data
    # compute the true values of time and memory
    truth_values_loc = np.logical_and(mem_all < threashold_mem, time_all < threashold_time, acc_all < threshold_acc)
    timming_all_filtered = time_all[truth_values_loc]
    acc_all_filtered = acc_all[truth_values_loc]
    memory_all_filtered = mem_all[truth_values_loc]
    # timming_all_filtered = timming_all_filtered[timming_all_filtered < threashold_time]
    # memory_all_filtered = memory_all_filtered[timming_all_filtered < threashold_time]
    # acc_all_filtered = acc_all_filtered[timming_all_filtered < threashold_time]
    return timming_all_filtered, memory_all_filtered, acc_all_filtered, time_all, mem_all, acc_all



#chng_list = plot_changes('/Users/kazem/Downloads/Mpclib/')
#print(chng_list)

csv_path = "./logs/final_log.csv"
import pandas as pd
df = pd.read_csv(csv_path)
p_names = df['QP Problem Name'].unique()
# for p in p_names:
#     df_p = filter(df, **{'QP Problem Name': p})
#     plot_csv_timing(df_p)
plot_csv_timing(df)

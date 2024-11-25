import casadi as ca
import numpy as np
from scipy.spatial.transform import Rotation
from pegasus.simulator.logic.backends import Backend
from pegasus.simulator.logic.state import State

class NonlinearController(Backend):
    def __init__(self, trajectory_file=None, results_file=None, reverse=False):
        self.input_ref = [0.0, 0.0, 0.0, 0.0]
        self.p = np.zeros((3,))
        self.R = Rotation.identity()
        self.w = np.zeros((3,))
        self.v = np.zeros((3,))
        self.a = np.zeros((3,))
        self.int = np.array([0.0, 0.0, 0.0])

        self.m = 1.50
        self.g = 9.81
        self.reverse = reverse
        self.trajectory = self.read_trajectory_from_csv(trajectory_file) if trajectory_file else None
        self.total_time = 0.0 if self.trajectory is not None and self.trajectory.size > 0 else -5.0
        self.index = 0
        self.max_index = self.trajectory.shape[0] if self.trajectory is not None else 1

        self.received_first_state = False
        self.results_files = results_file
        self.time_vector, self.desired_position_over_time, self.position_over_time = [], [], []
        self.position_error_over_time, self.velocity_error_over_time = [], []
        self.atittude_error_over_time, self.attitude_rate_error_over_time = [], []

        self.T = 1
        self.N = 15

        # -------------------- States -------------------- #
        # So far the gimbal is not added as part of the model
        self.x_u = ca.SX.sym('x_u')
        self.y_u = ca.SX.sym('y_u')
        self.z_u = ca.SX.sym('z_u')
        self.theta_u = ca.SX.sym('theta_u')
        self.psi_u = ca.SX.sym('psi_u')
        self.states_u = ca.vertcat(self.x_u, self.y_u, self.z_u, self.theta_u, self.psi_u)
        # TODO: Check the usage of "n_states_u", which has not been adapted here.

        # -------------------- Controls -------------------- #
        self.v_u = ca.SX.sym('v_u')
        self.omega_2_u = ca.SX.sym('omega_2_u')
        self.omega_3_u = ca.SX.sym('omega_3_u')
        self.controls_u = ca.vertcat(self.v_u, self.omega_2_u, self.omega_3_u)

        self.U = ca.SX.sym('U', self.controls_u.numel(), self.N)
        self.P = ca.SX.sym('P', self.states_u.numel() + 3)
        self.X = ca.SX.sym('X', self.states_u.numel(), (self.N + 1))
        self.setup_nmpc()

    def setup_nmpc(self):
        obj = 0
        g = []
        self.X[:, 0] = self.P[:5]
        for k in range(self.N):
            st, con = self.X[:, k], self.U[:, k]
            f_val = self.dynamic_model(st, con)
            self.X[:, k+1] = st + self.T * f_val
            obj += ca.norm_2(self.X[0:3, k] - self.P[5:8])**2
            g = ca.vertcat(g, self.X[2, k], self.X[3, k])
        self.nlp = {'f': obj, 'x': self.U.reshape((-1, 1)), 'g': g, 'p': self.P}
        self.opts = {
            'ipopt': {
                'max_iter': 100,
                'print_level': 0,
                'acceptable_tol': 1e-8,
                'acceptable_obj_change_tol': 1e-6
            },
            'print_time': 0
        }
        self.solver = ca.nlpsol('solver', 'ipopt', self.nlp, self.opts)

    def dynamic_model(self, states, controls):
        return ca.vertcat(
            controls[0] * ca.cos(states[4]) * ca.cos(states[3]),
            controls[0] * ca.sin(states[4]) * ca.cos(states[3]),
            controls[0] * ca.sin(states[3]),
            controls[1],
            controls[2]
        )

    def read_trajectory_from_csv(self, file_name: str):
        return np.flip(np.genfromtxt(file_name, delimiter=','), axis=0)

    def start(self):
        self.reset_statistics()

    def stop(self):
        if self.results_files is None:
            return
        statistics = {
            "time": np.array(self.time_vector),
            "p": np.vstack(self.position_over_time),
            "desired_p": np.vstack(self.desired_position_over_time),
            "ep": np.vstack(self.position_error_over_time),
            "ev": np.vstack(self.velocity_error_over_time),
            "er": np.vstack(self.atittude_error_over_time),
            "ew": np.vstack(self.attitude_rate_error_over_time),
        }
        np.savez(self.results_files, **statistics)

    def update_sensor(self, sensor_type: str, data):
        pass

    def update_state(self, state: State):
        self.p = state.position
        self.R = Rotation.from_quat(state.attitude)
        self.w = state.angular_velocity
        self.v = state.linear_velocity
        self.received_first_state = True

    def input_reference(self):
        return self.input_ref

    def update(self, dt: float):
        if not self.received_first_state:
            return
        self.total_time += dt
        if self.index < self.max_index - 1 and self.total_time >= self.trajectory[self.index + 1, 0]:
            self.index += 1
        p_ref = self.trajectory[self.index, 1:4] if self.trajectory is not None else self.pd(self.total_time)
        p_current = np.hstack((self.p, self.R.as_euler('xyz', degrees=False)[1], self.R.as_euler('xyz', degrees=False)[2]))
        args = {
            'p': ca.vertcat(p_current, p_ref),
            'x0': ca.DM.zeros((self.U.numel(), 1)),
            'lbx': -ca.inf, 'ubx': ca.inf,
            'lbg': [75, -0.26]*self.N,
            'ubg': [150, 0.26]*self.N
        }
        sol = self.solver(x0=args['x0'], lbx=args['lbx'], ubx=args['ubx'], lbg=args['lbg'], ubg=args['ubg'], p=args['p'])
        u_optimal = ca.reshape(sol['x'], self.controls_u.numel(), self.N)
        self.input_ref = [float(u_optimal[0, 0]), float(u_optimal[1, 0]), float(u_optimal[2, 0]), 0.0]
        self.track_statistics(p_ref)

    def reset_statistics(self):
        self.index = 0
        self.total_time = 0.0 if self.trajectory is not None else -5.0
        self.time_vector, self.desired_position_over_time, self.position_over_time = [], [], []
        self.position_error_over_time, self.velocity_error_over_time = [], []
        self.atittude_error_over_time, self.attitude_rate_error_over_time = [], []

    def track_statistics(self, p_ref):
        ep = self.p - p_ref
        ev = self.v - np.zeros(3)
        e_R = np.zeros(3)
        e_w = np.zeros(3)
        self.time_vector.append(self.total_time)
        self.position_over_time.append(self.p)
        self.desired_position_over_time.append(p_ref)
        self.position_error_over_time.append(ep)
        self.velocity_error_over_time.append(ev)
        self.atittude_error_over_time.append(e_R)
        self.attitude_rate_error_over_time.append(e_w)

    # Trajectory functions for completeness with original interface
    def pd(self, t, s=0.6, reverse=False):
        x, z = t, 1 / s * np.exp(-0.5 * np.power(t/s, 2)) + 1.0
        y = -1 / s * np.exp(-0.5 * np.power(t/s, 2)) + 4.5 if reverse else 1 / s * np.exp(-0.5 * np.power(t/s, 2))
        return np.array([x, y, z])

    def d_pd(self, t, s, reverse=False):
        return np.array([1.0, -(t * np.exp(-np.power(t, 2)/(2 * s ** 2))) / s ** 3, -(t * np.exp(-np.power(t, 2)/(2 * s ** 2))) / s ** 3])

    def dd_pd(self, t, s, reverse=False):
        return np.array([0.0, (t ** 2 * np.exp(-np.power(t, 2) / (2 * s ** 2))) / s ** 5 - np.exp(-np.power(t, 2) / (2 * s ** 2)) / s ** 3,
                         (t ** 2 * np.exp(-np.power(t, 2) / (2 * s ** 2))) / s ** 5 - np.exp(-np.power(t, 2) / (2 * s ** 2)) / s ** 3])

    def ddd_pd(self, t, s, reverse=False):
        return np.array([0.0, (3 * t * np.exp(-np.power(t, 2) / (2 * s ** 2))) / s ** 5 - (t ** 3 * np.exp(-np.power(t, 2) / (2 * s ** 2))) / s ** 7,
                         (3 * t * np.exp(-np.power(t, 2) / (2 * s ** 2))) / s ** 5 - (t ** 3 * np.exp(-np.power(t, 2) / (2 * s ** 2))) / s ** 7])

    def yaw_d(self, t, s):
        return 0.0

    def d_yaw_d(self, t, s):
        return 0.0

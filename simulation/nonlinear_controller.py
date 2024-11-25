# Imports to be able to log to the terminal with fancy colors
import carb

# Imports from the Pegasus library
from pegasus.simulator.logic.state import State
from pegasus.simulator.logic.backends import Backend

# Auxiliary scipy and numpy modules
import numpy as np
from scipy.spatial.transform import Rotation

# Imports modules needed for MPC controller
import cvxpy as cp
from scipy.linalg import expm
import control


class NonlinearController(Backend):
    def __init__(self,
                 trajectory_file: str = None,
                 results_file: str = None,
                 reverse=False):

        # The current rotor references [rad/s]
        self.input_ref = [0.0, 0.0, 0.0, 0.0]

        # Vehicle states
        self.p = np.zeros((3,))  # Position
        self.R: Rotation = Rotation.identity()  # Attitude
        self.w = np.zeros((3,))  # Angular velocity
        self.v = np.zeros((3,))  # Linear velocity

        # Vehicle dynamics
        self.m = 1.5  # Mass in Kg
        self.g = 9.81  # Gravity in m/s^2

        self.Ix = 1.
        self.Iy = 1.
        self.Iz = 1.5

        # Initialize trajectory
        # Read the target trajectory from a CSV file inside the trajectories directory
        # if a trajectory is provided. Otherwise, just perform the hard-coded trajectory provided with this controller
        if trajectory_file is not None:
            self.trajectory = self.read_trajectory_from_csv(trajectory_file)
            self.index = 0
            self.max_index, _ = self.trajectory.shape
            self.total_time = 0.0
        # Use the built-in trajectory hard-coded for this controller
        else:
            # Set the initial time for starting when using the built-in trajectory (the time is also used in this case
            # as the parametric value)
            self.total_time = -5.0
            # Signal that we will not use a received trajectory
            self.trajectory = None
            self.max_index = 1

        # Initialize controller parameters
        self.nx = 12  # State dimensions
        self.nu = 4  # Control dimensions

        self.Q = np.eye(12)
        # self.Q[8, 8] = 16.  # z velocity
        self.Q[9, 9] = 10.  # x position
        self.Q[10, 10] = 10.  # y position
        self.Q[11, 11] = 25.  # z position (smaller than x and y)
        self.Q[0, 0] = 800.  # roll angle
        self.Q[1, 1] = 800.  # pitch angle
        self.Q[2, 2] = 100.  # yaw angle

        self.R_cost = np.eye(self.nu) * 0.001
        self.R_cost[0, 0] = 0.047  # Thrust effort

        self.horizon = 10  # MPC prediction horizon
        self.dt = 0.1  # MPC timestep

        # State and input constraints
        self.x_min = np.array([-np.pi, -np.pi, -np.pi, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf])
        self.x_max = np.array([np.pi, np.pi, np.pi, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])
        self.u_min = np.array([0.8 * self.m * self.g, -np.inf, -np.inf, -np.inf])
        self.u_max = np.array([1.5 * self.m * self.g, np.inf, np.inf, np.inf])

        self.hover_thrust = self.m * self.g

        self.received_first_state = False

        self.discretize_dynamics()
        self.reset_statistics()

    def read_trajectory_from_csv(self, file_name: str):
        """Read trajectory from a CSV file."""
        return np.flip(np.genfromtxt(file_name, delimiter=','), axis=0)

    def discretize_dynamics(self):
        """Discretize dynamics using zero-order hold."""
        A_cont = np.zeros((12, 12))
        A_cont[0, 3], A_cont[1, 4], A_cont[2, 5] = 1.0, 1.0, 1.0
        A_cont[6, 1], A_cont[7, 0] = -self.g, self.g
        A_cont[9, 6], A_cont[10, 7], A_cont[11, 8] = 1.0, 1.0, 1.0

        B_cont = np.zeros((12, 4))
        B_cont[3, 1], B_cont[4, 2], B_cont[5, 3] = 1 / self.Ix, 1 / self.Iy, 1 / self.Iz
        B_cont[8, 0] = 1 / self.m

        # AB_cont = np.vstack((np.hstack((A_cont, B_cont)), np.zeros((4, 16))))
        # AB_discrete = expm(AB_cont * self.dt)
        #
        # self.A_zoh = AB_discrete[:12, :12]
        # self.B_zoh = AB_discrete[:12, 12:]

        C = np.eye(12)
        D = np.zeros((12, 4))

        sys = control.StateSpace(A_cont, B_cont, C, D)
        sys_discrete = control.c2d(sys, self.dt, method='zoh')

        self.A_zoh = np.array(sys_discrete.A)
        self.B_zoh = np.array(sys_discrete.B)

    def input_reference(self):
        """
        Return the latest target angular velocities for each rotor of the vehicle.

        Returns:
            A list with the target angular velocities for each individual rotor.
        """
        return self.input_ref

    def update(self, dt: float):
        """Main controller update function."""
        if not self.received_first_state:
            return

        self.total_time += dt

        # Reference updates
        p_ref, v_ref, yaw_ref = self.get_reference_state(dt)

        euler_angles = self.R.as_euler('xyz', degrees=False)
        x_init = np.hstack((euler_angles, self.w, self.v, self.p))

        # Define references for the MPC
        rx = np.hstack((np.zeros(6), v_ref, p_ref))

        # MPC variables
        x = cp.Variable((self.nx, self.horizon + 1))
        u = cp.Variable((self.nu, self.horizon))

        # MPC cost and constraints
        cost = 0
        constraints = [x[:, 0] == x_init]
        for t in range(self.horizon):
            cost += cp.quad_form(rx - x[:, t], self.Q) + cp.quad_form(u[:, t], self.R_cost)
            constraints += [x[:, t + 1] == self.A_zoh @ x[:, t] + self.B_zoh @ u[:, t]]
            # constraints += [self.x_min <= x[:, t], x[:, t] <= self.x_max]
            # constraints += [self.u_min <= u[:, t], u[:, t] <= self.u_max]

        cost += cp.quad_form(rx - x[:, self.horizon], self.Q)
        prob = cp.Problem(cp.Minimize(cost), constraints)

        prob.solve(solver=cp.OSQP, verbose=False)

        u_optimized = u[:, 0].value
        thrust = u_optimized[0] + self.m * self.g
        torque = u_optimized[1:]

        # Map thrust and torque to rotor velocities
        if self.vehicle:
            self.input_ref = self.vehicle.force_and_torques_to_velocities(thrust, torque)

    def get_reference_state(self, dt):
        """Get interpolated reference state."""
        self.total_time += dt

        # Check if we need to update to the next trajectory index
        if self.index < self.max_index - 1 and self.total_time >= self.trajectory[self.index + 1, 0]:
            self.index += 1

        # Update using an external trajectory
        if self.trajectory is not None:
            # the target positions [m], velocity [m/s], accelerations [m/s^2], jerk [m/s^3], yaw-angle [rad], yaw-rate [rad/s]
            p_ref = np.array(
                [self.trajectory[self.index, 1], self.trajectory[self.index, 2], self.trajectory[self.index, 3]])
            v_ref = np.array(
                [self.trajectory[self.index, 4], self.trajectory[self.index, 5], self.trajectory[self.index, 6]])
            a_ref = np.array(
                [self.trajectory[self.index, 7], self.trajectory[self.index, 8], self.trajectory[self.index, 9]])
            j_ref = np.array(
                [self.trajectory[self.index, 10], self.trajectory[self.index, 11], self.trajectory[self.index, 12]])
            yaw_ref = self.trajectory[self.index, 13]
            yaw_rate_ref = self.trajectory[self.index, 14]
        # Or update the reference using the built-in trajectory
        else:
            s = 0.6
            p_ref = self.pd(self.total_time, s, self.reverse)
            v_ref = self.d_pd(self.total_time, s, self.reverse)
            a_ref = self.dd_pd(self.total_time, s, self.reverse)
            j_ref = self.ddd_pd(self.total_time, s, self.reverse)
            yaw_ref = self.yaw_d(self.total_time, s)
            yaw_rate_ref = self.d_yaw_d(self.total_time, s)

        return p_ref, v_ref, yaw_ref

    def update_state(self, state: State):
        """
        Update the current state of the vehicle.

        Args:
            state (State): The current state of the vehicle.
        """
        self.p = state.position
        self.R = Rotation.from_quat(state.attitude)
        self.w = state.angular_velocity
        self.v = state.linear_velocity
        self.received_first_state = True

    def reset_statistics(self):
        """Reset internal variables."""
        self.index = 0
        self.total_time = 0.0
        self.received_first_state = False

    def stop(self):
        """
        Stopping the controller. Saving the statistics data for plotting later
        """
        self.reset_statistics()

    def start(self):
        """
        Reset the control and trajectory index
        """
        self.reset_statistics()

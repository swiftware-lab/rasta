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

        # Initialize trajectory
        if trajectory_file is not None:
            print("Trajectory file detected.")
            self.trajectory = self.read_trajectory_from_csv(trajectory_file)
        else:
            print("Using built-in trajectory.")
            self.trajectory = None

        # Initialize controller parameters
        self.nx = 12  # State dimensions
        self.nu = 4  # Control dimensions
        self.Q = np.diag([
            10.0, 10.0, 10.0,  # Orientation errors (roll, pitch, yaw)
            1.0, 1.0, 1.0,     # Angular velocities
            10.0, 10.0, 20.0,  # Linear velocities
            20.0, 20.0, 50.0   # Position errors
        ])
        self.R_cost = np.eye(self.nu) * 0.001  # Control effort cost
        self.horizon = 10  # MPC prediction horizon
        self.dt = 0.1  # MPC timestep

        # State and input constraints
        self.x_min = np.array([-np.pi, -np.pi, -np.pi, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf, -np.inf])
        self.x_max = np.array([np.pi, np.pi, np.pi, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf, np.inf])
        self.u_min = np.array([0.8 * self.m * self.g, -0.5, -0.5, -0.5])
        self.u_max = np.array([1.5 * self.m * self.g, 0.5, 0.5, 0.5])

        self.hover_thrust = self.m * self.g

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
        B_cont[3, 1], B_cont[4, 2], B_cont[5, 3] = 1 / self.m, 1 / self.m, 1 / self.m
        B_cont[8, 0] = 1 / self.m

        AB_cont = np.vstack((np.hstack((A_cont, B_cont)), np.zeros((4, 16))))
        AB_discrete = expm(AB_cont * self.dt)
        self.A_zoh = AB_discrete[:12, :12]
        self.B_zoh = AB_discrete[:12, 12:]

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
        p_ref, v_ref, yaw_ref = self.get_reference_state()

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
            constraints += [self.x_min <= x[:, t], x[:, t] <= self.x_max]
            constraints += [self.u_min <= u[:, t], u[:, t] <= self.u_max]

        cost += cp.quad_form(rx - x[:, self.horizon], self.Q)
        prob = cp.Problem(cp.Minimize(cost), constraints)

        prob.solve(solver=cp.OSQP, verbose=False)

        if prob.status == cp.OPTIMAL:
            u_optimized = u[:, 0].value
            thrust = u_optimized[0]
            torque = u_optimized[1:]

            # Map thrust and torque to rotor velocities
            if self.vehicle:
                self.input_ref = self.vehicle.force_and_torques_to_velocities(thrust, torque)

    def get_reference_state(self):
        """Get interpolated reference state."""
        if self.trajectory is None:
            return np.zeros(3), np.zeros(3), 0.0

        # Interpolate trajectory data
        p_ref = self.trajectory[self.index, 1:4]
        v_ref = self.trajectory[self.index, 4:7]
        yaw_ref = self.trajectory[self.index, 13]

        if self.index < len(self.trajectory) - 1:
            self.index += 1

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

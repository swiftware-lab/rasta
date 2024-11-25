#!/usr/bin/env python
"""
| File: nonlinear_controller.py
"""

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

        # The current state of the vehicle expressed in the inertial frame (in ENU)
        self.p = np.zeros((3,))  # The vehicle position
        self.R: Rotation = Rotation.identity()  # The vehicle attitude
        self.w = np.zeros((3,))  # The angular velocity of the vehicle
        self.v = np.zeros((3,))  # The linear velocity of the vehicle in the inertial frame
        self.a = np.zeros((3,))  # The linear acceleration of the vehicle in the inertial frame

        self.int = np.array([0.0, 0.0, 0.0])

        # Define the dynamic parameters for the vehicle
        self.m = 1.50  # Mass in Kg
        self.g = 9.81  # The gravity acceleration ms^-2

        # Read the target trajectory from a CSV file inside the trajectories directory
        # if a trajectory is provided. Otherwise, just perform the hard-coded trajectory provided with this controller
        if trajectory_file is not None:
            print("Trajectory file is detected.")
            self.trajectory = self.read_trajectory_from_csv(trajectory_file)
            self.index = 0
            self.max_index, _ = self.trajectory.shape
            self.total_time = 0.0
        # Use the built-in trajectory hard-coded for this controller
        else:
            print("Trajectory file is missing.")
            # Set the initial time for starting when using the built-in trajectory (the time is also used in this case
            # as the parametric value)
            self.total_time = -5.0
            # Signal that we will not used a received trajectory
            self.trajectory = None
            self.max_index = 1

        self.reverse = reverse

        # Auxiliar variable, so that we only start sending motor commands once we get the state of the vehicle
        self.received_first_state = False

        # Initialize parameters for MPC
        self.nx = 12  # 3 orientation (roll, pitch, yaw) + 3 angular velocity + 3 linear velocity + 3 position
        self.nu = 4  # Control dimension [thrust, torque_x, torque_y, torque_z]
        self.Q = np.diag([
            10.0, 10.0, 10.0,  # Roll, pitch, yaw (critical for stability)
            1.0, 1.0, 1.0,  # Angular velocities
            10.0, 10.0, 20.0,  # Velocities (higher priority for z velocity)
            20.0, 20.0, 50.0  # Positions (z position is most critical)
        ])
        self.R_cost = np.eye(self.nu) * 0.001  # Control effort cost
        self.hover_thrust = self.m * self.g
        self.horizon = 10
        self.dt = 0.1

        self.discretize_dynamics()

        # Lists used for analysing performance statistics
        self.results_files = results_file
        # self.time_vector = []
        # self.desired_position_over_time = []
        # self.position_over_time = []
        # self.position_error_over_time = []
        # self.velocity_error_over_time = []
        # self.atittude_error_over_time = []
        # self.attitude_rate_error_over_time = []

    def read_trajectory_from_csv(self, file_name: str):
        """Auxiliar method used to read the desired trajectory from a CSV file

        Args:
            file_name (str): A string with the name of the trajectory inside the trajectories directory

        Returns:
            np.ndarray: A numpy matrix with the trajectory desired states over time
        """

        # Read the trajectory to a pandas frame
        return np.flip(np.genfromtxt(file_name, delimiter=','), axis=0)

    def start(self):
        """
        Reset the control and trajectory index
        """
        self.reset_statistics()
        self.discretize_dynamics()

    def stop(self):
        """
        Stopping the controller. Saving the statistics data for plotting later
        """

        # Check if we should save the statistics to some file or not
        if self.results_files is None:
            return

        # statistics = {}
        # statistics["time"] = np.array(self.time_vector)
        # statistics["p"] = np.vstack(self.position_over_time)
        # statistics["desired_p"] = np.vstack(self.desired_position_over_time)
        # statistics["ep"] = np.vstack(self.position_error_over_time)
        # statistics["ev"] = np.vstack(self.velocity_error_over_time)
        # statistics["er"] = np.vstack(self.atittude_error_over_time)
        # statistics["ew"] = np.vstack(self.attitude_rate_error_over_time)
        # np.savez(self.results_files, **statistics)
        # carb.log_warn("Statistics saved to: " + self.results_files)

        self.reset_statistics()

    def update_sensor(self, sensor_type: str, data):
        """
        Do nothing. For now ignore all the sensor data and just use the state directly for demonstration purposes.
        This is a callback that is called at every physics step.

        Args:
            sensor_type (str): The name of the sensor providing the data
            data (dict): A dictionary that contains the data produced by the sensor
        """
        pass

    def update_state(self, state: State):
        """
        Method that updates the current state of the vehicle. This is a callback that is called at every physics step

        Args:
            state (State): The current state of the vehicle.
        """
        self.p = state.position
        self.R = Rotation.from_quat(state.attitude)
        self.w = state.angular_velocity
        self.v = state.linear_velocity

        self.received_first_state = True

    def input_reference(self):
        """
        Method that is used to return the latest target angular velocities to be applied to the vehicle

        Returns:
            A list with the target angular velocities for each individual rotor of the vehicle
        """
        return self.input_ref

    def discretize_dynamics(self):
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

    def update(self, dt: float):
        """Method that implements the nonlinear control law and updates the target angular velocities for each rotor.
        This method will be called by the simulation on every physics step

        Args:
            dt (float): The time elapsed between the previous and current function calls (s).
        """

        if not self.received_first_state:
            return

        # -------------------------------------------------
        # Update the references for the controller to track
        # -------------------------------------------------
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

        # -------------------------------------------------
        # Start the controller implementation
        # -------------------------------------------------

        # Convert self.R to Euler angles (roll, pitch, yaw)
        euler_angles = self.R.as_euler('xyz', degrees=False)  # Extract as radians
        x_init = np.hstack((euler_angles, self.w, self.v, self.p)).astype(np.float64)

        rx = np.array([
            0.0, 0.0, yaw_ref,  # Target roll, pitch, yaw
            0.0, 0.0, 0.0,  # Target angular rates (roll_rate, pitch_rate, yaw_rate)
            v_ref[0], v_ref[1], v_ref[2],  # Target velocities in x, y, z directions
            p_ref[0], p_ref[1], p_ref[2]  # Target positions in x, y, z
        ], dtype=np.float64)

        x = cp.Variable((self.nx, self.horizon + 1))
        u = cp.Variable((self.nu, self.horizon))

        cost = 0.0
        constraints = [x[:, 0] == x_init]
        for t in range(self.horizon):
            cost += cp.quad_form(rx - x[:, t], self.Q) + cp.quad_form(u[:, t], self.R_cost)

            # Add the dynamic constraint for state evolution
            constraints += [x[:, t + 1] == self.A_zoh @ x[:, t] + self.B_zoh @ u[:, t]]

        cost += cp.quad_form(rx - x[:, self.horizon], self.Q)
        prob = cp.Problem(cp.Minimize(cost), constraints)

        prob.solve(solver=cp.OSQP, verbose=False)

        if prob.status == cp.OPTIMAL:
            u_optimized = u[:, 0].value
            thrust = u_optimized[0]
            torque = u_optimized[1:]

            if self.vehicle:
                self.input_ref = self.vehicle.force_and_torques_to_velocities(thrust, torque)

        # ----------------------------
        # Statistics to save for later
        # ----------------------------
        self.time_vector.append(self.total_time)
        self.position_over_time.append(self.p)
        self.desired_position_over_time.append(p_ref)

    @staticmethod
    def vee(S):
        """Auxiliary function that computes the 'v' map which takes elements from so(3) to R^3.

        Args:
            S (np.array): A matrix in so(3)
        """
        return np.array([-S[1, 2], S[0, 2], -S[0, 1]])

    def reset_statistics(self):

        self.index = 0
        # If we received an external trajectory, reset the time to 0.0
        if self.trajectory is not None:
            self.total_time = 0.0
        # if using the internal trajectory, make the parametric value start at -5.0
        else:
            self.total_time = -5.0

        # Reset the lists used for analysing performance statistics
        self.time_vector = []
        self.desired_position_over_time = []
        self.position_over_time = []
        self.position_error_over_time = []
        self.velocity_error_over_time = []
        self.atittude_error_over_time = []
        self.attitude_rate_error_over_time = []

    # ---------------------------------------------------
    # Definition of an exponential trajectory for example
    # This can be used as a reference if not trajectory file is passed
    # as an argument to the constructor of this class
    # ---------------------------------------------------

    def pd(self, t, s, reverse=False):
        """The desired position of the built-in trajectory

        Args:
            t (float): The parametric value that guides the equation
            s (float): How steep and agressive the curve is
            reverse (bool, optional): Choose whether we want to flip the curve (so that we can have 2 drones almost touching). Defaults to False.

        Returns:
            np.ndarray: A 3x1 array with the x, y ,z desired [m]
        """

        x = t
        z = 1 / s * np.exp(-0.5 * np.power(t / s, 2)) + 1.0
        y = 1 / s * np.exp(-0.5 * np.power(t / s, 2))

        if reverse == True:
            y = -1 / s * np.exp(-0.5 * np.power(t / s, 2)) + 4.5

        return np.array([x, y, z])

    def d_pd(self, t, s, reverse=False):
        """The desired velocity of the built-in trajectory

        Args:
            t (float): The parametric value that guides the equation
            s (float): How steep and agressive the curve is
            reverse (bool, optional): Choose whether we want to flip the curve (so that we can have 2 drones almost touching). Defaults to False.

        Returns:
            np.ndarray: A 3x1 array with the d_x, d_y ,d_z desired [m/s]
        """

        x = 1.0
        y = -(t * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 3)
        z = -(t * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 3)

        if reverse == True:
            y = (t * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 3)

        return np.array([x, y, z])

    def dd_pd(self, t, s, reverse=False):
        """The desired acceleration of the built-in trajectory

        Args:
            t (float): The parametric value that guides the equation
            s (float): How steep and agressive the curve is
            reverse (bool, optional): Choose whether we want to flip the curve (so that we can have 2 drones almost touching). Defaults to False.

        Returns:
            np.ndarray: A 3x1 array with the dd_x, dd_y ,dd_z desired [m/s^2]
        """

        x = 0.0
        y = (np.power(t, 2) * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 5) - np.exp(
            -np.power(t, 2) / (2 * np.power(s, 2))) / np.power(s, 3)
        z = (np.power(t, 2) * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 5) - np.exp(
            -np.power(t, 2) / (2 * np.power(s, 2))) / np.power(s, 3)

        if reverse == True:
            y = np.exp(-np.power(t, 2) / (2 * np.power(s, 2))) / np.power(s, 3) - (
                        np.power(t, 2) * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 5)

        return np.array([x, y, z])

    def ddd_pd(self, t, s, reverse=False):
        """The desired jerk of the built-in trajectory

        Args:
            t (float): The parametric value that guides the equation
            s (float): How steep and agressive the curve is
            reverse (bool, optional): Choose whether we want to flip the curve (so that we can have 2 drones almost touching). Defaults to False.

        Returns:
            np.ndarray: A 3x1 array with the ddd_x, ddd_y ,ddd_z desired [m/s^3]
        """
        x = 0.0
        y = (3 * t * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 5) - (
                    np.power(t, 3) * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 7)
        z = (3 * t * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 5) - (
                    np.power(t, 3) * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 7)

        if reverse == True:
            y = (np.power(t, 3) * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 7) - (
                        3 * t * np.exp(-np.power(t, 2) / (2 * np.power(s, 2)))) / np.power(s, 5)

        return np.array([x, y, z])

    def yaw_d(self, t, s):
        """The desired yaw of the built-in trajectory

        Args:
            t (float): The parametric value that guides the equation
            s (float): How steep and agressive the curve is
            reverse (bool, optional): Choose whether we want to flip the curve (so that we can have 2 drones almost touching). Defaults to False.

        Returns:
            np.ndarray: A float with the desired yaw in rad
        """
        return 0.0

    def d_yaw_d(self, t, s):
        """The desired yaw_rate of the built-in trajectory

        Args:
            t (float): The parametric value that guides the equation
            s (float): How steep and agressive the curve is
            reverse (bool, optional): Choose whether we want to flip the curve (so that we can have 2 drones almost touching). Defaults to False.

        Returns:
            np.ndarray: A float with the desired yaw_rate in rad/s
        """
        return 0.0

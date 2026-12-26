"""An arm in the simulator MuJoCo, whose hand follows a moving pose. Then somebody pushes the hand.

The hand yields like a spring: a force F displaces it by F / K, where K is the stiffness.

MuJoCo and Axode read the same file. Axode computes the torques, and MuJoCo moves the arm.
Start the program with the argument --show to watch it. It needs the package mujoco:

    pip install mujoco
"""

import contextlib
import pathlib
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

import axode
import overdot

FILE = pathlib.Path(__file__).parents[1] / "robots" / "arm.urdf"
STEP = 1e-3  # in s
STIFFNESS = np.diag([1000.0, 1000.0, 1000.0, 50.0, 50.0, 50.0])  # in N/m and N m
POSTURE = np.array([0.0, 0.5, 0.0, 1.6, 0.0, np.pi - 2.1, 0.0])  # the hand points downwards


def desired_pose(start, t):
    """The desired pose of the hand with its first two time derivatives.

    The hand runs through a figure eight once, and tilts to and fro. It starts at the given pose,
    returns to it and stays there.
    """
    duration = 4.0  # in s
    progress = 2 * np.pi * overdot.time(min(t, duration), order=2) / duration
    angle = progress - np.sin(progress)  # without velocity at the start and at the end
    position = overdot.array([0.08 * np.sin(2 * angle), 0.2 * np.sin(angle), 0.0])
    tilt = axode.exp(overdot.array([0.4 * np.sin(angle), 0, 0]))
    return axode.make_pose(
        overdot.constant(start[:3, 3]) + position, tilt @ overdot.constant(start[:3, :3])
    )


class Controller:
    """Lets the hand move as if a spring and a damper connected it with its goal."""

    def __init__(self, robot):
        self.kinematics = axode.Kinematics(robot, order=1)  # with one time derivative
        self.dynamics = axode.DynamicMatrices(robot)
        self.hand = axode.FrameMotion(robot, "hand", order=1)
        self.task = axode.TrackingTask(6, robot.nv, order=1)
        # Its updates fail if the arm is almost stretched out
        self.task_dynamics = axode.TaskDynamics(6, robot.nv, min_distance_to_singularity=0.02)
        self.damping = axode.DampingDesign(6)
        self.control = axode.PdPlus(6, robot.nv)

    def compute_torques(self, q, v, goal):
        self.kinematics.update(q, v)
        self.dynamics.update(self.kinematics)
        self.hand.update(self.kinematics)
        equation = self.dynamics.equation_of_motion
        self.task.clear()
        axode.track_pose(self.hand, goal, self.task)
        self.task_dynamics.update(equation, self.task.jacobian)
        self.damping.update(self.task_dynamics.inertia, STIFFNESS, damping_ratio=1.0)
        # Seven joints can do more than move the hand. These torques pull the elbow back
        others = equation.gravity_torques - 20.0 * (q - POSTURE) - 3.0 * v
        self.control.update(
            self.task_dynamics, self.task, v, STIFFNESS, self.damping.matrix, others
        )
        return self.control.torques


def main(show=False):
    robot = axode.load_urdf(FILE)
    model = mujoco.MjModel.from_xml_path(str(FILE))
    model.opt.timestep = STEP
    data = mujoco.MjData(model)
    # MuJoCo may arrange the joints in another order
    joints = [model.joint(body.joint_name) for body in robot.bodies if body.joint.nv == 1]
    q_index = [joint.qposadr[0] for joint in joints]
    v_index = [joint.dofadr[0] for joint in joints]
    data.qpos[q_index] = POSTURE

    controller = Controller(robot)
    kinematics = axode.Kinematics(robot, order=0)
    kinematics.update(POSTURE)
    start = kinematics.pose_of("hand")

    hand = data.body("hand")
    largest_error = 0.0  # in m
    viewer = mujoco.viewer.launch_passive(model, data) if show else contextlib.nullcontext()
    with viewer:
        print("time | force on the hand | distance between the hand and its goal | F / K")
        for i in range(8501):
            t = i * STEP
            mujoco.mj_step1(model, data)  # computes what depends on the position and the velocity
            goal = desired_pose(start, t)
            torques = controller.compute_torques(data.qpos[q_index], data.qvel[v_index], goal)
            data.qfrc_applied[v_index] = torques

            # The hand needs less than a second to come to rest after the force changed
            displacement = hand.xpos - overdot.value(goal)[:3, 3]
            force = hand.xfrc_applied[:3]
            expected = force / STIFFNESS[0, 0]
            if t < 4.5 or 5.5 < t < 6.5 or 7.5 < t:
                largest_error = max(largest_error, np.linalg.norm(displacement - expected))
            if i % 500 == 0:
                lengths = [np.linalg.norm(x) for x in (force, 1e3 * displacement, 1e3 * expected)]
                print("{:.1f} s | {:4.1f} N | {:4.1f} mm | {:4.1f} mm".format(t, *lengths))

            hand.xfrc_applied[:3] = [20, 50, -10] if 4.5 <= t < 6.5 else 0  # in N
            mujoco.mj_step2(model, data)
            if show:
                viewer.sync()
                time.sleep(STEP)
    print(f"Largest error: {1e3 * largest_error:.2f} mm")
    assert largest_error < 1e-3


if __name__ == "__main__":
    main(show="--show" in sys.argv)

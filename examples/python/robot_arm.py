"""The hand of an arm with seven joints follows a moving pose, although it starts beside it.

The model of the arm is assembled link by link.
"""

import numpy as np

import axode
import overdot

LENGTHS = [0.3, 0.2, 0.2, 0.2, 0.2, 0.1, 0.1]  # in m
MASSES = [4.0, 3.0, 3.0, 2.0, 2.0, 1.0, 1.0]  # in kg
STIFFNESS = np.diag([1000.0, 1000.0, 1000.0, 50.0, 50.0, 50.0])  # in N/m and N m
JOINT_DAMPING = 3.0  # in N m s
STEP = 2e-3  # in s


def make_arm():
    """Seven links in a row, whose joints turn and bend the arm in alternation."""
    builder = axode.RobotBuilder("arm")
    parent, end_of_parent = "world", axode.make_pose()
    for i, (length, mass) in enumerate(zip(LENGTHS, MASSES, strict=True)):
        name = f"link{i + 1}"
        builder.add_link(
            name,
            parent=parent,
            joint=axode.Joint.revolute([0, 0, 1] if i % 2 == 0 else [0, 1, 0]),
            placement=end_of_parent,
            inertia=axode.Inertia.from_center_of_mass(
                mass,
                center_of_mass=[0, 0, length / 2],
                inertia_about_center_of_mass=0.005 * mass * np.eye(3),
            ),
        )
        parent, end_of_parent = name, axode.make_pose([0, 0, length])
    builder.add_frame("hand", parent, end_of_parent)
    return builder.build()


def desired_pose(t):
    """The desired pose of the hand with its first two time derivatives.

    The hand points downwards and moves along a circle, while it tilts to and fro.
    """
    angle = np.pi * overdot.time(t, order=2)
    position = overdot.array([0.5 + 0.1 * np.cos(angle), 0.1 * np.sin(angle), 0.3])
    downwards = overdot.constant(np.diag([-1.0, 1.0, -1.0]))
    tilt = axode.exp(overdot.array([0.3 * np.sin(angle), 0, 0]))
    return axode.make_pose(position, tilt @ downwards)


def main():
    model = make_arm()
    nv = model.nv

    kinematics = axode.Kinematics(model, order=1)  # with one time derivative
    dynamics = axode.DynamicMatrices(model)
    hand = axode.FrameMotion(model, "hand", order=1)
    task = axode.TrackingTask(6, nv, order=1)
    # Its updates fail if the arm is almost stretched out
    task_dynamics = axode.TaskDynamics(6, nv, min_distance_to_singularity=0.02)
    damping = axode.DampingDesign(6)
    control = axode.PdPlus(6, nv)
    forward_dynamics = axode.ForwardDynamics(model)  # for the simulation

    q = np.array([0.2, 0.5, 0.2, 1.3, 0.0, 1.3, 0.0])
    v = np.zeros(nv)
    print("time | distance and angle between the hand and its goal | height of the elbow")
    for i in range(2501):
        t = i * STEP
        kinematics.update(q, v)
        dynamics.update(kinematics)
        hand.update(kinematics)
        equation = dynamics.equation_of_motion

        # Control: the hand moves as if a spring and a damper connected it with its goal
        task.clear()
        axode.track_pose(hand, desired_pose(t), task)
        task_dynamics.update(equation, task.jacobian)
        damping.update(task_dynamics.inertia, STIFFNESS, damping_ratio=1.0)
        # Seven joints can do more than move the hand. Without these torques, the elbow would fall
        others = equation.gravity_torques - JOINT_DAMPING * v
        control.update(task_dynamics, task, v, STIFFNESS, damping.matrix, others)

        error = overdot.value(task.error)
        distance, angle = np.linalg.norm(error[:3]), np.linalg.norm(error[3:])
        height = overdot.value(kinematics.pose_of("link4"))[2, 3]
        if i % 250 == 0:
            print(f"{t:.1f} | {distance:.1e} m, {angle:.1e} rad | {height:.2f} m")

        # Simulation
        forward_dynamics.update(kinematics, control.torques)
        v = v + STEP * forward_dynamics.acceleration
        q = model.integrate(q, v, STEP)

    assert distance < 1e-3
    assert angle < 1e-2
    assert height > 0.6


if __name__ == "__main__":
    main()

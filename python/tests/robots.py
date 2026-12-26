"""Robots for the tests."""

import numpy as np

import axode
import overdot

X, Y, Z = np.eye(3)


def make_link_inertia(length, mass=1.0):
    """A rod along z with the given length."""
    moments = mass * np.array([length**2 / 12 + 0.01, length**2 / 12 + 0.01, 0.005])
    return axode.Inertia.from_center_of_mass(mass, [0, 0, length / 2], np.diag(moments))


def make_arm(num_joints=7):
    """An arm whose joints turn about z and y in turn, with a frame called hand."""
    builder = axode.RobotBuilder("arm")
    parent, length = "world", 0.1
    for i in range(num_joints):
        builder.add_link(
            f"link{i + 1}",
            parent=parent,
            joint=axode.Joint.revolute(Y if i % 2 else Z),
            placement=axode.make_pose([0, 0, length]),
            inertia=make_link_inertia(0.2, 2.0),
        )
        parent, length = f"link{i + 1}", 0.2
    builder.add_frame("hand", parent, axode.make_pose([0, 0, 0.2]))
    return builder.build()


def make_floating_robot():
    """A free body that carries two arms with different types of joints."""
    inertia = make_link_inertia(0.3)
    builder = axode.RobotBuilder("floating robot")
    builder.add_link("base", joint=axode.Joint.free(), inertia=make_link_inertia(0.5, 5.0))
    builder.add_link(
        "shoulder",
        parent="base",
        joint=axode.Joint.spherical(),
        placement=axode.make_pose([0.2, 0, 0.5]),
        inertia=inertia,
    )
    builder.add_link(
        "elbow",
        parent="shoulder",
        joint=axode.Joint.revolute(Y),
        placement=axode.make_pose([0, 0, 0.3]),
        inertia=inertia,
    )
    builder.add_link(
        "slider",
        parent="base",
        joint=axode.Joint.prismatic(X),
        placement=axode.make_pose([-0.2, 0, 0.5]),
        inertia=inertia,
    )
    builder.add_frame("hand", "elbow", axode.make_pose([0, 0, 0.3]))
    return builder.build()


def make_motion(model):
    """A motion of a robot as a function of time.

    The quaternions do not have the length one, as if they came from an interpolation that does not
    care about them.
    """
    start = model.random_configuration(np.random.default_rng(5))
    amplitude = np.random.default_rng(6).normal(size=model.nq)
    return lambda t: overdot.constant(start) + overdot.constant(0.2 * amplitude) * np.sin(t)


def make_kinematics(model, *state):
    """The kinematics for a configuration, and maybe for a velocity and an acceleration."""
    kinematics = axode.Kinematics(model, order=len(state) - 1)
    kinematics.update(*state)
    return kinematics


def make_equation(model, q, v):
    """The equation of motion of a robot."""
    dynamics = axode.DynamicMatrices(model)
    dynamics.update(make_kinematics(model, q, v))
    return dynamics.equation_of_motion

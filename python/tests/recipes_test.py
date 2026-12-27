"""Code that the documentation of some functions recommends, for example help(axode.attach)."""

import numpy as np

import axode
import overdot
from robots import make_arm, make_equation, make_kinematics, make_link_inertia

ARM = make_arm()
Q, V = np.random.default_rng(3).uniform(-1, 1, (2, ARM.nv))


def test_other_gravity():
    turned = axode.make_pose([0.1, 0.2, 0.3], axode.exp([0, np.pi / 2, 0]))
    moon = axode.RobotBuilder("moon").set_gravity([0, 0, -1.62]).build()
    robot = axode.attach(moon, axode.Frame(axode.BodyId.WORLD, turned), ARM)
    # As seen from the robot, the gravity has another direction instead
    seen = turned[:3, :3].T @ [0, 0, -1.62]
    expected = axode.attach(axode.RobotBuilder("room").set_gravity(seen).build(), "world", ARM)
    zero = np.zeros(ARM.nv)
    torques = []
    for model in (robot, expected):
        dynamics = axode.InverseDynamics(model)
        dynamics.update(Q, zero, zero)
        torques.append(dynamics.torques)
    np.testing.assert_allclose(*torques, atol=1e-12)


def test_force_torque_sensor():
    tool = axode.RobotBuilder("tool")
    tool.add_link("sensor", joint=axode.Joint.free(), inertia=make_link_inertia(0.1, 0.5))
    robot = axode.attach(ARM, "hand", tool.build())
    sensor = robot.find_body("sensor")
    q, zero = robot.neutral_configuration(), np.zeros(robot.nv)
    q[: ARM.nv] = Q
    dynamics = axode.InverseDynamics(robot)
    dynamics.update(q, zero, zero)
    wrench = dynamics.torques[sensor.v_index : sensor.v_index + 6]
    hand = axode.FrameMotion(ARM, "hand", order=0)
    hand.update(make_kinematics(ARM, Q))
    weight = hand.pose[:3, :3].T @ [0, 0, 0.5 * 9.81]  # along the axes of the sensor
    np.testing.assert_allclose(wrench[:3], weight, atol=1e-12)
    np.testing.assert_allclose(wrench[3:], np.cross([0, 0, 0.05], weight), atol=1e-12)


def test_impact():
    hand = axode.FrameMotion(ARM, "hand", order=1)
    hand.update(make_kinematics(ARM, Q, V))
    mass_matrix = make_equation(ARM, Q, V).mass_matrix
    jacobian = hand.jacobian[:3]
    j, zero = overdot.value(jacobian), np.zeros(ARM.nv)
    equation = axode.EquationOfMotion(mass_matrix, np.zeros_like(mass_matrix), zero)
    impact = axode.ConstrainedMotion(3, ARM.nv)
    bounce = np.array([0, 0, 0.8])  # the coefficient of restitution along the normal
    impact.update(equation, zero, zero, jacobian, -(1 + bounce) * (j @ V))
    after = V + impact.acceleration
    np.testing.assert_allclose(j @ after, -bounce * (j @ V), atol=1e-12)
    np.testing.assert_allclose(mass_matrix @ (after - V), j.T @ impact.constraint_force, atol=1e-12)


# https://stackoverflow.com/questions/79713589
def test_joints_with_a_given_motion():
    joints = [1, 4]
    given, torques = np.array([2.0, -1.0]), np.linspace(-1, 1, ARM.nv)
    rows = np.eye(ARM.nv)[joints]
    motion = axode.ConstrainedMotion(2, ARM.nv)
    motion.update(make_equation(ARM, Q, V), V, torques, overdot.constant(rows), given)
    np.testing.assert_allclose(motion.acceleration[joints], given, atol=1e-12)
    dynamics = axode.InverseDynamics(ARM)
    dynamics.update(Q, V, motion.acceleration)
    needed = torques + rows.T @ motion.constraint_force
    np.testing.assert_allclose(dynamics.torques, needed, atol=1e-12)


def test_wheel_on_the_ground():
    radius = 0.3
    builder = axode.RobotBuilder("cart")
    joint = axode.Joint.planar([0, 0, 1])
    start = axode.make_pose([0, 0, radius])
    builder.add_link("cart", joint=joint, placement=start, inertia=make_link_inertia(0.2, 5.0))
    joint = axode.Joint.revolute([0, 1, 0])
    builder.add_link("wheel", parent="cart", joint=joint, inertia=make_link_inertia(0.1))
    cart = builder.build()
    q = np.array([0.1, 0.2, 0.4, 1.7])
    v = np.array([0.6 * np.cos(q[2]), 0.6 * np.sin(q[2]), 0.5, 0.6 / radius])  # it rolls
    center = axode.FrameMotion(cart, "wheel", order=1)
    center.update(make_kinematics(cart, q, v))
    d = overdot.constant([0, 0, radius])
    jacobian = center.jacobian[:3] + axode.skew(d) @ center.jacobian[3:]
    rolling = axode.LinearConstraints(3, 4, order=1)
    axode.roll_wheel(center, [0, 1, 0], radius, rolling)
    accelerations = []
    for rows in (jacobian, rolling.matrix):
        np.testing.assert_allclose(overdot.value(rows) @ v, 0, atol=1e-12)
        motion = axode.ConstrainedMotion(3, 4)
        motion.update(make_equation(cart, q, v), v, np.array([0, 0, 0, 1.0]), rows)
        accelerations.append(motion.acceleration)
    np.testing.assert_allclose(*accelerations, atol=1e-12)


def test_violation_as_another_variable():
    nv = ARM.nv
    alone = axode.LinearConstraints(1, nv)
    constraints = axode.LinearConstraints(1, nv + 1)
    cost = axode.QuadraticCost(nv + 1)
    distance = axode.BodyDistance(0.05, V, -1.0)
    axode.avoid_collision(distance, 0.02, 10.0, alone)
    matrix = np.hstack([alone.matrix, [[1.0]]])
    axode.add_lower_bound(matrix, alone.lower, constraints)
    cost.add_deviation([0.0], 1e4, nv)
    np.testing.assert_allclose(constraints.matrix, [[*V, 1]])
    np.testing.assert_allclose(constraints.lower, [1.0 - 10.0 * 0.03])
    np.testing.assert_allclose(np.diag(cost.hessian), [*np.zeros(nv), 1e4])


def test_steps_of_poses():
    first, second = (
        axode.exp([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
        axode.exp([0.3, 0, 0.1, 1.0, 0, -0.4]),
    )
    dt = 0.1
    twist = axode.log(axode.inverse(first) @ second) / dt
    np.testing.assert_allclose(first @ axode.exp(dt * twist), second, atol=1e-12)
    omega = axode.log(second[:3, :3] @ first[:3, :3].T) / dt
    np.testing.assert_allclose(axode.exp(dt * omega) @ first[:3, :3], second[:3, :3], atol=1e-12)

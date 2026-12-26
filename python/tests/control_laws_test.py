"""Tests of the control laws."""

import numpy as np
import pytest

import axode
import overdot
from robots import make_arm

RNG = np.random.default_rng(9)
STIFFNESS, DAMPING = np.diag([100.0, 200, 300, 10, 20, 30]), np.diag([10.0, 20, 30, 1, 2, 3])


class System:
    """An arm in a certain state, whose hand has to follow a pose."""

    def __init__(self, order=0):
        self.model = make_arm()
        self.v = overdot.with_derivatives(*RNG.normal(size=(order + 1, 7)))
        kinematics = axode.Kinematics(self.model, order=order + 1)
        kinematics.update(RNG.normal(size=7), self.v)
        dynamics = axode.DynamicMatrices(self.model, order=order)
        dynamics.update(kinematics)
        self.equation = dynamics.equation_of_motion
        hand = axode.FrameMotion(self.model, "hand", order=order + 1)
        hand.update(kinematics)
        self.task = axode.TrackingTask(6, 7, order=order + 1)
        desired_twist = overdot.with_derivatives(*RNG.normal(size=(order + 3, 6)))
        axode.track_pose(hand, axode.exp(desired_twist), self.task)
        self.dynamics = axode.TaskDynamics(6, 7, order=order)
        self.dynamics.update(self.equation, self.task.jacobian)
        if order == 0:
            self.v = overdot.value(self.v)

    def closed_loop(self, torques):
        """The relative velocity of the task, its rate of change, and the error."""
        equation = self.equation
        bias = equation.coriolis_matrix @ self.v + equation.gravity_torques
        acceleration = np.linalg.solve(equation.mass_matrix, torques - bias)
        task = self.task
        velocity = overdot.value(task.jacobian) @ self.v - overdot.value(task.reference_velocity)
        rate = (
            overdot.value(task.jacobian) @ acceleration
            + overdot.derivative(task.jacobian, 1) @ self.v
            - overdot.derivative(task.reference_velocity, 1)
        )
        return velocity, rate, overdot.value(task.error)


def test_pd_plus():
    system = System()
    control = axode.PdPlus(6, 7)
    assert control.order == 0
    np.testing.assert_array_equal(control.torques, np.zeros(7))
    for others in RNG.normal(size=(2, 7)):  # without any influence on the task
        control.update(system.dynamics, system.task, system.v, STIFFNESS, DAMPING, others)
        velocity, rate, error = system.closed_loop(control.torques)
        force = system.dynamics.inertia @ rate + system.dynamics.coriolis_matrix @ velocity
        np.testing.assert_allclose(force + DAMPING @ velocity + STIFFNESS @ error, 0, atol=1e-9)
    with pytest.raises(ValueError, match="the last argument is missing"):
        control.update(system.dynamics, system.task, system.v, STIFFNESS, DAMPING)


def test_feedback_linearization():
    system = System()
    control = axode.FeedbackLinearization(6, 7)
    inertia = np.diag([1.0, 2, 3, 4, 5, 6])
    arguments = (system.dynamics, system.task, system.v)
    for others in RNG.normal(size=(2, 7)):
        control.update(*arguments, inertia, STIFFNESS, DAMPING, others=others)
        velocity, rate, error = system.closed_loop(control.torques)
        total = inertia @ rate + DAMPING @ velocity + STIFFNESS @ error
        np.testing.assert_allclose(total, 0, atol=1e-9)
    with pytest.raises(ValueError, match="positive definite"):
        control.update(*arguments, -inertia, STIFFNESS, DAMPING, others)
    with pytest.raises(ValueError, match="the last argument is missing"):
        control.update(*arguments, inertia, STIFFNESS, DAMPING)


def test_control_of_all_joints():
    system = System()
    task = axode.TrackingTask(7, 7, order=1)
    error, desired_velocity, desired_acceleration = RNG.normal(size=(3, 7))
    axode.track_coordinates(
        overdot.with_derivatives(error, system.v),
        overdot.constant(np.eye(7)),
        overdot.with_derivatives(np.zeros(7), desired_velocity, desired_acceleration),
        task,
    )
    dynamics = axode.TaskDynamics(7, 7)
    dynamics.update(system.equation)
    control = axode.PdPlus(7, 7)
    gains = np.diag(np.arange(1.0, 8.0))
    control.update(dynamics, task, system.v, 10 * gains, gains)
    equation = system.equation
    expected = (
        equation.mass_matrix @ desired_acceleration
        + equation.coriolis_matrix @ desired_velocity
        + equation.gravity_torques
        - 10 * gains @ error
        - gains @ (system.v - desired_velocity)
    )
    np.testing.assert_allclose(control.torques, expected, atol=1e-10)


def test_results_that_are_not_usable():
    system = System()
    control, others = axode.PdPlus(6, 7), np.zeros(7)
    never_updated = axode.TaskDynamics(6, 7)
    with pytest.raises(ValueError, match="update has not been called or has raised an error"):
        control.update(never_updated, system.task, system.v, STIFFNESS, DAMPING, others)
    with pytest.raises(ValueError, match="infinite or NaN"):
        control.update(system.dynamics, system.task, others * np.nan, STIFFNESS, DAMPING, others)
    singular = overdot.constant(np.zeros((6, 7)))
    with pytest.raises(axode.SingularityError):
        system.dynamics.update(system.equation, singular)
    with pytest.raises(ValueError, match="update has not been called or has raised an error"):
        control.update(system.dynamics, system.task, system.v, STIFFNESS, DAMPING, others)


def test_derivatives_of_torques():
    system = System(order=1)
    others = overdot.constant(np.ones(7))
    pd_plus = axode.PdPlus(6, 7, order=1)
    pd_plus.update(system.dynamics, system.task, system.v, STIFFNESS, DAMPING, others)
    linearization = axode.FeedbackLinearization(6, 7, order=1)
    linearization.update(
        system.dynamics, system.task, system.v, np.eye(6), STIFFNESS, DAMPING, others
    )
    assert pd_plus.torques.order == linearization.torques.order == 1


def test_wrong_orders():
    system = System()
    with pytest.raises(ValueError, match="order of dynamics has to be at least 1, but it is 0"):
        axode.PdPlus(6, 7, order=1).update(
            system.dynamics, system.task, overdot.constant(system.v), STIFFNESS, DAMPING
        )
    slow_task = axode.TrackingTask(6, 7, order=0)
    slow_task.append(np.zeros(6), np.ones((6, 7)), np.zeros(6))
    with pytest.raises(ValueError, match="order of task has to be at least 1, but it is 0"):
        axode.PdPlus(6, 7).update(system.dynamics, slow_task, system.v, STIFFNESS, DAMPING)
    with pytest.raises(ValueError, match="another size"):
        axode.PdPlus(5, 7).update(
            system.dynamics, system.task, system.v, STIFFNESS, DAMPING, np.zeros(7)
        )


def test_damping_design():
    root = RNG.normal(size=(6, 6)) + 3 * np.eye(6)
    inertia = root @ root.T
    damping = axode.DampingDesign(6)
    assert damping.rows == 6
    damping.update(inertia, STIFFNESS, 0.7)
    np.testing.assert_allclose(damping.matrix, damping.matrix.T)
    # All modes have the same damping ratio
    system = np.block(
        [
            [np.zeros((6, 6)), np.eye(6)],
            [-np.linalg.solve(inertia, STIFFNESS), -np.linalg.solve(inertia, damping.matrix)],
        ]
    )
    poles = np.linalg.eigvals(system)
    np.testing.assert_allclose(-poles.real / np.abs(poles), 0.7)
    before = damping.matrix
    damping.update(overdot.with_derivatives(inertia, inertia), STIFFNESS, damping_ratio=1.0)
    np.testing.assert_allclose(damping.matrix, before / 0.7)
    with pytest.raises(ValueError):
        damping.update(-inertia, STIFFNESS, 1.0)


def make_adaptive_gains():
    linear, saturation = np.array([10.0, 20.0]), np.array([1.0, 2.0])
    growth, shrinkage = np.array([0.5, 0.6]), np.array([0.7, 0.9])
    return axode.AdaptiveFeedbackGains(
        linear=linear, saturation=saturation, growth=growth, shrinkage=shrinkage, min_deviation=0.01
    )


def test_adaptive_feedback():
    gains = make_adaptive_gains()
    assert (gains.min_deviation, gains.excitation) == (0.01, 5e-7)
    np.testing.assert_array_equal(gains.growth, [0.5, 0.6])
    feedback = axode.AdaptiveFeedback(2)
    assert (feedback.size, feedback.order) == (2, 0)
    error, deviation = np.array([0.1, -0.7]), np.array([0.2, 0.3])
    feedback.update(gains, error, deviation)
    w = np.exp(-0.5 * error**2 / (deviation**2 + 0.01**2))
    expected = w * gains.linear * error + (1 - w) * gains.saturation * np.tanh(error)
    np.testing.assert_allclose(feedback.value, expected)
    rate = (gains.growth - gains.shrinkage * w) * deviation + 5e-7
    np.testing.assert_allclose(feedback.deviation_rate, rate)
    with pytest.raises(ValueError, match="deviation"):
        feedback.update(gains, error, -deviation)


def test_derivatives_of_adaptive_feedback():
    """The derivative contains the one of the deviation, which is a state."""
    gains, step = make_adaptive_gains(), 1e-5
    error, rate = np.array([0.1, -0.7]), np.array([1.0, 2.0])
    deviation = np.array([0.2, 0.3])
    feedback = axode.AdaptiveFeedback(2, order=1)
    feedback.update(gains, overdot.with_derivatives(error, rate), deviation)
    values = []
    for sign in (1, -1):
        plain = axode.AdaptiveFeedback(2)
        time = sign * step
        later = deviation + time * overdot.value(feedback.deviation_rate)
        plain.update(gains, error + time * rate, later)
        values.append(plain.value)
    np.testing.assert_allclose(
        overdot.derivative(feedback.value, 1), (values[0] - values[1]) / (2 * step), rtol=1e-6
    )
    with pytest.raises(TypeError, match="error is a plain array"):
        feedback.update(gains, error, deviation)

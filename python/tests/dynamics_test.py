"""Tests of the dynamics of robots, and of their partial derivatives."""

import numpy as np
import pytest

import axode
import overdot
from robots import make_arm, make_equation, make_floating_robot, make_kinematics, make_motion

RNG = np.random.default_rng(11)


@pytest.fixture(params=[make_arm, make_floating_robot])
def model(request):
    return request.param()


@pytest.fixture
def state(model):
    """A configuration, a velocity and an acceleration."""
    return model.random_configuration(RNG), *RNG.normal(size=(2, model.nv))


def compute_torques(model, q, v, a):
    inverse_dynamics = axode.InverseDynamics(model)
    inverse_dynamics.update(q, v, a)
    return inverse_dynamics.torques


# --- Forces and accelerations --------------------------------------------------------------------


def test_inverse_dynamics(model, state):
    q, v, a = state
    equation = make_equation(model, q, v)
    expected = equation.mass_matrix @ a + equation.coriolis_matrix @ v + equation.gravity_torques
    np.testing.assert_allclose(compute_torques(model, q, v, a), expected, atol=1e-11)


def test_derivatives_of_torques(model):
    motion = make_motion(model)(overdot.time(0.3, order=4))
    inverse_dynamics = axode.InverseDynamics(model, order=2)
    assert (inverse_dynamics.order, inverse_dynamics.model) == (2, model)
    inverse_dynamics.update(motion)
    torques = inverse_dynamics.torques

    v = axode.velocity(model, motion)
    kinematics = axode.Kinematics(model, order=3)
    kinematics.update(motion)
    dynamics = axode.DynamicMatrices(model, order=2)
    dynamics.update(kinematics)
    equation = dynamics.equation_of_motion
    v2 = overdot.truncate(v, 2)
    expected = (
        equation.mass_matrix @ overdot.dt(v)
        + equation.coriolis_matrix @ v2
        + equation.gravity_torques
    )
    for k in range(3):
        scale = np.max(np.abs(overdot.derivative(expected, k)))
        np.testing.assert_allclose(
            overdot.derivative(torques, k), overdot.derivative(expected, k), atol=1e-11 * scale
        )
    inverse_dynamics.update(model.normalize(overdot.value(motion)), v)
    np.testing.assert_allclose(
        overdot.derivative(inverse_dynamics.torques, 2), overdot.derivative(torques, 2)
    )


def test_unclear_motions(model, state):
    q, v, a = state
    inverse_dynamics = axode.InverseDynamics(model)
    np.testing.assert_allclose(
        inverse_dynamics.torques,
        compute_torques(model, model.neutral_configuration(), 0 * v, 0 * v),
        atol=1e-13,
    )
    with pytest.raises(TypeError, match=r"use update\(q, v\) or update\(q, v, a\)"):
        inverse_dynamics.update(q)
    with pytest.raises(TypeError, match=r"use update\(q, v, a\)"):
        inverse_dynamics.update(q, v)
    with pytest.raises(ValueError, match="order of v has to be at least 1, but it is 0"):
        inverse_dynamics.update(q, overdot.value_only(v))
    with pytest.raises(TypeError, match=r"overdot\.with_derivatives\(v, a, \.\.\.\)"):
        axode.InverseDynamics(model, order=1).update(q, v, a)
    with pytest.raises(ValueError, match="between 0 and 3, but it is 4"):
        axode.InverseDynamics(model, order=4)


def test_forward_dynamics(model, state):
    q, v, a = state
    forward_dynamics = axode.ForwardDynamics(model)
    assert forward_dynamics.model == model
    np.testing.assert_array_equal(forward_dynamics.acceleration, 0)
    forward_dynamics.update(make_kinematics(model, q, v), compute_torques(model, q, v, a))
    np.testing.assert_allclose(forward_dynamics.acceleration, a, atol=1e-10)
    with pytest.raises(ValueError, match="order of kinematics has to be at least 1, but it is 0"):
        forward_dynamics.update(make_kinematics(model, q), 0 * v)
    with pytest.raises(ValueError, match="torques"):
        forward_dynamics.update(make_kinematics(model, q, v), np.zeros(model.nv + 1))


def test_external_torques(model, state):
    q, v, _ = state
    kinematics = make_kinematics(model, q, v)
    hand = axode.FrameMotion(model, "hand", order=1)
    hand.update(kinematics)
    wrench = RNG.normal(size=6)
    expected = hand.jacobian.T @ overdot.constant(wrench)
    torques = axode.external_torques(kinematics, "hand", wrench)
    assert isinstance(torques, np.ndarray)
    np.testing.assert_allclose(torques, overdot.value(expected), atol=1e-14)
    torques = axode.external_torques(kinematics, model.find_frame("hand"), overdot.constant(wrench))
    assert torques.order == 1
    np.testing.assert_allclose(
        overdot.derivative(torques, 1), overdot.derivative(expected, 1), atol=1e-13
    )
    with pytest.raises(ValueError, match=r"shape \(6,\)"):
        axode.external_torques(kinematics, "hand", wrench[:3])


# --- Partial derivatives -------------------------------------------------------------------------


def test_linearization(model, state):
    q, v, a = state
    linearization = axode.Linearization(model)
    assert linearization.model == model
    linearization.update(make_kinematics(model, q, v, a))
    step = 1e-6

    def slope(torques):
        """The matrix of all partial derivatives of a function."""
        columns = [(torques(step * e) - torques(-step * e)) / (2 * step) for e in np.eye(model.nv)]
        return np.transpose(columns)

    stiffness = slope(lambda dq: compute_torques(model, model.integrate(q, dq, 1.0), v, a))
    damping = slope(lambda dv: compute_torques(model, q, v + dv, a))
    mass = slope(lambda da: compute_torques(model, q, v, a + da))
    np.testing.assert_allclose(linearization.stiffness_matrix, stiffness, atol=1e-6)
    np.testing.assert_allclose(linearization.damping_matrix, damping, atol=1e-6)
    np.testing.assert_allclose(linearization.mass_matrix, mass, atol=1e-6)
    with pytest.raises(ValueError, match="order of kinematics has to be at least 2, but it is 1"):
        linearization.update(make_kinematics(model, q, v))


def test_state_space(model, state):
    q, v, a = state
    nv = model.nv
    linearization = axode.Linearization(model)
    linearization.update(make_kinematics(model, q, v, a))
    system = axode.StateSpace(nv)
    np.testing.assert_array_equal(system.state_matrix, np.zeros((2 * nv, 2 * nv)))
    system.update(linearization)
    forward_dynamics = axode.ForwardDynamics(model)
    torques = compute_torques(model, q, v, a)

    def rate(deviation, extra_torques):
        """How fast the deviation from the motion changes."""
        q2, v2 = model.integrate(q, deviation[:nv], 1.0), v + deviation[nv:]
        forward_dynamics.update(make_kinematics(model, q2, v2), torques + extra_torques)
        later, earlier = (
            model.difference(model.integrate(q, v, t), model.integrate(q2, v2, t))
            for t in (1e-4, -1e-4)
        )
        return np.concatenate([(later - earlier) / 2e-4, forward_dynamics.acceleration - a])

    step = 1e-5
    deviation, extra_torques = RNG.normal(size=2 * nv), RNG.normal(size=nv)
    slope = (
        rate(step * deviation, step * extra_torques)
        - rate(-step * deviation, -step * extra_torques)
    ) / (2 * step)
    expected = system.state_matrix @ deviation + system.input_matrix @ extra_torques
    np.testing.assert_allclose(slope, expected, rtol=1e-5, atol=1e-4)


def test_regressor(model, state):
    q, v, _ = state
    reference_velocity, reference_acceleration = RNG.normal(size=(2, model.nv))
    kinematics, equation = make_kinematics(model, q, v), make_equation(model, q, v)
    m, c, g = equation.mass_matrix, equation.coriolis_matrix, equation.gravity_torques
    parameters = model.inertial_parameters()
    regressor = axode.Regressor(model)
    assert regressor.model == model
    assert regressor.torque.shape == (model.nv, 10 * model.num_bodies)

    regressor.update_torque(kinematics, reference_velocity, reference_acceleration)
    expected = m @ reference_acceleration + c @ reference_velocity + g
    np.testing.assert_allclose(regressor.torque @ parameters, expected, atol=1e-11)
    np.testing.assert_array_equal(regressor.gravity, 0)  # not updated yet
    regressor.update_momentum(kinematics)
    np.testing.assert_allclose(regressor.momentum @ parameters, m @ v, atol=1e-12)
    regressor.update_gravity(kinematics)
    np.testing.assert_allclose(regressor.gravity @ parameters, g, atol=1e-11)
    regressor.update_coriolis_transposed(kinematics)
    np.testing.assert_allclose(regressor.coriolis_transposed @ parameters, c.T @ v, atol=1e-11)
    with pytest.raises(ValueError, match="order of kinematics has to be at least 1, but it is 0"):
        regressor.update_gravity(make_kinematics(model, q))


def test_parameters_of_a_single_body(model, state):
    q, v, a = state
    body = model.bodies[-1]
    heavier = axode.Inertia.from_center_of_mass(2.0, [0.1, 0, 0], np.diag([0.02, 0.03, 0.04]))
    change = np.zeros(10 * model.num_bodies)
    change[body.parameter_index :][:10] = heavier.parameters() - body.inertia.parameters()
    changed = axode.with_inertial_parameters(model, model.inertial_parameters() + change)
    regressor = axode.Regressor(model)
    regressor.update_torque(make_kinematics(model, q, v), v, a)
    torques = [
        make_equation(robot, q, v).mass_matrix @ a
        + make_equation(robot, q, v).coriolis_matrix @ v
        + make_equation(robot, q, v).gravity_torques
        for robot in (model, changed)
    ]
    np.testing.assert_allclose(regressor.torque @ change, torques[1] - torques[0], atol=1e-10)


def test_jacobian_partials(model, state):
    q, v, _ = state
    partials = axode.JacobianPartials(model, "hand")
    assert (partials.model, partials.frame.name) == (model, "hand")
    partials.update(make_kinematics(model, q))
    assert partials.partials.shape == (model.nv, 6, model.nv)
    hand = axode.FrameMotion(model, "hand", order=1)
    hand.update(make_kinematics(model, q, v))
    np.testing.assert_allclose(
        np.tensordot(v, partials.partials, 1), overdot.derivative(hand.jacobian, 1), atol=1e-12
    )

    def jacobian(step):
        frame = axode.FrameMotion(model, "hand", order=0)
        frame.update(make_kinematics(model, model.integrate(q, np.eye(model.nv)[-1], step)))
        return frame.jacobian

    np.testing.assert_allclose(
        partials.partials[-1], (jacobian(1e-5) - jacobian(-1e-5)) / 2e-5, atol=1e-8
    )
    with pytest.raises(ValueError, match="read-only"):
        partials.partials[0, 0, 0] = 1

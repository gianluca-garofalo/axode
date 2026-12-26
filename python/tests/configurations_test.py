"""Tests of velocities and configurations."""

import numpy as np
import pytest

import axode
import overdot
from derivatives import check_derivatives
from robots import make_arm, make_floating_robot, make_kinematics, make_motion

RNG = np.random.default_rng(10)


@pytest.fixture(params=[make_arm, make_floating_robot])
def model(request):
    return request.param()


def test_velocity(model):
    motion, time, step = make_motion(model), 0.3, 1e-5
    v = axode.velocity(model, motion(overdot.time(time, order=3)))
    assert v.order == 2
    before, after = (
        overdot.value(motion(overdot.time(t, order=0))) for t in (time - step, time + step)
    )
    difference = model.difference(before, after) / (2 * step)
    np.testing.assert_allclose(overdot.value(v), difference, atol=1e-8)
    check_derivatives(
        lambda t: axode.velocity(model, motion(overdot.time(overdot.value(t), t.order + 1)))
    )


def test_velocity_at_rest(model):
    v = axode.velocity(model, overdot.constant(model.neutral_configuration()))
    assert v.order == overdot.CONSTANT
    np.testing.assert_array_equal(overdot.value(v), np.zeros(model.nv))
    with pytest.raises(TypeError, match="q is a plain array"):
        axode.velocity(model, model.neutral_configuration())
    with pytest.raises(ValueError, match="order of q has to be at least 1, but it is 0"):
        axode.velocity(model, overdot.value_only(model.neutral_configuration()))
    with pytest.raises(ValueError, match="configuration"):
        axode.velocity(model, overdot.constant(np.ones(model.nq + 1)))


def test_configuration_from_velocity(model):
    q = model.random_configuration(RNG)
    v = overdot.with_derivatives(*RNG.normal(size=(3, model.nv)))
    motion = axode.configuration_from_velocity(model, q, v)
    assert motion.order == 3
    np.testing.assert_allclose(overdot.value(motion), q, atol=1e-15)
    again = axode.velocity(model, motion)
    for k in range(3):
        np.testing.assert_allclose(
            overdot.derivative(again, k), overdot.derivative(v, k), atol=1e-12
        )
    assert axode.configuration_from_velocity(model, q, np.ones(model.nv)).order == 1
    with pytest.raises(ValueError, match=r"without overdot\.constant"):
        axode.configuration_from_velocity(model, q, overdot.constant(np.ones(model.nv)))
    with pytest.raises(ValueError, match="between 0 and 3, but it is 4"):
        axode.configuration_from_velocity(
            model, q, overdot.with_derivatives(*np.ones((5, model.nv)))
        )


def test_configuration_rate(model):
    q, v = model.random_configuration(RNG), RNG.normal(size=model.nv)
    motion = axode.configuration_from_velocity(model, q, v)
    rate = axode.configuration_rate(model, q, v)
    np.testing.assert_allclose(rate, overdot.derivative(motion, 1), atol=1e-15)


def test_dof_positions():
    q, v = RNG.normal(size=(2, 7))
    positions = axode.dof_positions(make_kinematics(make_arm(), q, v))
    np.testing.assert_array_equal(overdot.value(positions), q)
    np.testing.assert_array_equal(overdot.derivative(positions, 1), v)

    model = make_floating_robot()
    q = model.random_configuration(RNG)
    positions = axode.dof_positions(make_kinematics(model, q))
    assert isinstance(positions, np.ndarray)
    assert np.isnan(positions).sum() == 9  # those of the free and the spherical joint
    for name in ("elbow", "slider"):
        body = model.find_body(name)
        assert positions[body.v_index] == q[body.q_index]


def test_configuration_error_of_simple_joints():
    model = make_arm()
    q, v = RNG.normal(size=(2, 7))
    desired = overdot.with_derivatives(*RNG.normal(size=(3, 7)))
    error = axode.ConfigurationError(model, order=1)
    assert (error.order, error.model) == (1, model)
    np.testing.assert_array_equal(overdot.value(error.error), 0)
    error.update(make_kinematics(model, q, v), desired)
    expected = overdot.with_derivatives(q, v) - desired
    for k in range(2):
        np.testing.assert_allclose(
            overdot.derivative(error.error, k), overdot.derivative(expected, k), atol=1e-15
        )
        np.testing.assert_array_equal(
            overdot.derivative(error.reference_velocity, k), overdot.derivative(desired, k + 1)
        )


def test_configuration_error_of_joints_with_quaternions():
    model = make_floating_robot()
    q, desired = (model.random_configuration(RNG) for _ in range(2))
    desired_motion = axode.configuration_from_velocity(model, desired, RNG.normal(size=model.nv))
    error = axode.ConfigurationError(model, order=0)
    error.update(make_kinematics(model, q), desired_motion)
    desired_velocity = overdot.value(axode.velocity(model, desired_motion))

    base, shoulder = model.find_body("base"), model.find_body("shoulder")
    for body, rows in ((base, slice(0, 6)), (shoulder, slice(3, 6))):
        part = slice(body.q_index, body.q_index + body.joint.nq)
        dofs = slice(body.v_index, body.v_index + body.joint.nv)
        relative = np.linalg.inv(body.joint.transform(q[part])) @ body.joint.transform(
            desired[part]
        )
        pose_error = axode.pose_error(np.linalg.inv(relative))
        np.testing.assert_allclose(error.error[dofs], pose_error[rows], atol=1e-13)
        twist = np.zeros(6)
        twist[rows] = desired_velocity[dofs]
        np.testing.assert_allclose(
            error.reference_velocity[dofs], axode.map_twist(relative, twist)[rows], atol=1e-13
        )


def test_mistakes_with_configuration_errors():
    model = make_arm()
    kinematics = make_kinematics(model, np.zeros(7))
    error = axode.ConfigurationError(model, order=0)
    with pytest.raises(TypeError, match="desired is a plain array"):
        error.update(kinematics, np.zeros(7))
    with pytest.raises(ValueError, match="order of kinematics has to be at least 1, but it is 0"):
        axode.ConfigurationError(model, order=1).update(kinematics, overdot.constant(np.zeros(7)))
    with pytest.raises(ValueError, match="another robot model"):
        axode.ConfigurationError(make_arm(), order=0).update(
            kinematics, overdot.constant(np.zeros(7))
        )

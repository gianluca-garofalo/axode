"""Tests of joints that are driven through springs."""

import numpy as np
import pytest

import axode
import overdot

RNG = np.random.default_rng(15)
STIFFNESS = np.array([[200.0, 10.0], [10.0, 100.0]])
DAMPING, MOTOR_INERTIA = np.diag([1.0, 2.0]), np.diag([0.3, 0.4])


@pytest.fixture
def transmission():
    return axode.ElasticTransmission(
        stiffness=STIFFNESS, damping=DAMPING, motor_inertia=MOTOR_INERTIA
    )


def test_parameters(transmission):
    assert transmission.size == 2
    np.testing.assert_array_equal(transmission.stiffness, STIFFNESS)
    np.testing.assert_array_equal(transmission.damping, DAMPING)
    np.testing.assert_array_equal(transmission.motor_inertia, MOTOR_INERTIA)
    np.testing.assert_allclose(transmission.compliance, np.linalg.inv(STIFFNESS))
    without_damping = axode.ElasticTransmission(stiffness=STIFFNESS, motor_inertia=MOTOR_INERTIA)
    np.testing.assert_array_equal(without_damping.damping, np.zeros((2, 2)))
    with pytest.raises(ValueError, match="stiffness"):
        axode.ElasticTransmission(stiffness=-STIFFNESS, motor_inertia=MOTOR_INERTIA)
    with pytest.raises(TypeError):  # nobody would know which is which
        axode.ElasticTransmission(STIFFNESS, MOTOR_INERTIA)


def test_springs(transmission):
    q, dq, ddq = RNG.normal(size=(3, 2))
    r, dr, ddr = RNG.normal(size=(3, 2))
    joints, motors = overdot.with_derivatives(q, dq, ddq), overdot.with_derivatives(r, dr, ddr)
    torques = transmission.spring_torques(joints, motors)
    assert torques.order == 1
    np.testing.assert_allclose(overdot.value(torques), STIFFNESS @ (r - q) + DAMPING @ (dr - dq))
    np.testing.assert_allclose(
        overdot.derivative(torques, 1), STIFFNESS @ (dr - dq) + DAMPING @ (ddr - ddq)
    )
    plain = transmission.spring_torques(overdot.truncate(joints, 1), motors)
    assert isinstance(plain, np.ndarray)
    at_rest = transmission.spring_torques(overdot.constant(q), overdot.constant(r))
    assert at_rest.order == overdot.CONSTANT
    np.testing.assert_allclose(overdot.value(at_rest), STIFFNESS @ (r - q))
    assert transmission.spring_energy(q, r) == pytest.approx(0.5 * (r - q) @ STIFFNESS @ (r - q))
    with pytest.raises(TypeError, match="joint_positions is a plain array"):
        transmission.spring_torques(q, motors)
    with pytest.raises(ValueError, match="order of motor_positions has to be at least 1"):
        transmission.spring_torques(joints, overdot.value_only(r))


def test_springs_without_damping():
    transmission = axode.ElasticTransmission(stiffness=STIFFNESS, motor_inertia=MOTOR_INERTIA)
    q, dq, r, dr = RNG.normal(size=(4, 2))
    plain = transmission.spring_torques(q, r)
    assert isinstance(plain, np.ndarray)
    np.testing.assert_allclose(plain, STIFFNESS @ (r - q))
    joints, motors = overdot.with_derivatives(q, dq), overdot.with_derivatives(r, dr)
    torques = transmission.spring_torques(joints, motors)
    assert torques.order == 1
    np.testing.assert_allclose(overdot.derivative(torques, 1), STIFFNESS @ (dr - dq))


def test_motors(transmission):
    q, torques = (overdot.with_derivatives(*RNG.normal(size=(4, 2))) for _ in range(2))
    r = transmission.motor_positions(q, torques)
    assert r.order == 3
    compliance = np.linalg.inv(STIFFNESS)
    for k in range(4):
        expected = overdot.derivative(q, k) + compliance @ overdot.derivative(torques, k)
        np.testing.assert_allclose(overdot.derivative(r, k), expected)
    motor_torques = transmission.motor_torques(r, torques)
    assert motor_torques.order == 1
    for k in range(2):
        expected = MOTOR_INERTIA @ overdot.derivative(r, k + 2) + overdot.derivative(torques, k)
        np.testing.assert_allclose(overdot.derivative(motor_torques, k), expected)

    plain = transmission.motor_positions([1, 2], [3, 4])
    np.testing.assert_allclose(plain, [1, 2] + compliance @ [3, 4])
    at_rest = transmission.motor_torques(overdot.constant([1, 2]), [3, 4])
    np.testing.assert_array_equal(at_rest, [3, 4])
    with pytest.raises(ValueError, match="order of motor_positions has to be at least 2"):
        transmission.motor_torques(overdot.truncate(r, 1), torques)


def test_positions_at_rest(transmission):
    motors = np.array([0.5, -0.4])

    def gravity(q):
        assert isinstance(q, np.ndarray)
        return 10 * np.sin(q)

    q = transmission.joint_positions_at_rest(motors, gravity)
    np.testing.assert_allclose(STIFFNESS @ (motors - q), gravity(q), atol=1e-9)
    with pytest.raises(axode.SingularityError, match="soft"):
        transmission.joint_positions_at_rest(motors, lambda q: -1000 * q)
    with pytest.raises(ZeroDivisionError):  # errors of the function pass through
        transmission.joint_positions_at_rest(motors, lambda q: 1 / 0)
    with pytest.raises(ValueError):
        transmission.joint_positions_at_rest(motors, lambda q: np.zeros(3))


def test_energy_control():
    torques, gravity, error, velocity = RNG.normal(size=(4, 2))
    result = axode.control_elastic_energy(
        torques,
        0.7,
        gravity,
        error,
        velocity,
        stiffness=STIFFNESS,
        damping=DAMPING,
        energy_gain=3.0,
    )
    expected = torques - 3 * 0.7 * (torques - gravity) - STIFFNESS @ error - DAMPING @ velocity
    np.testing.assert_allclose(result, expected)

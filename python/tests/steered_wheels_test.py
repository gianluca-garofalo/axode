"""Tests of vehicles with steered wheels."""

import numpy as np
import pytest

import axode
import overdot

RNG = np.random.default_rng(16)
POSITIONS = np.array([[0.5, 0.3], [0.5, -0.3], [-0.5, 0.3], [-0.5, -0.3]])


def steer(motion):
    """The angles of all wheels."""
    return overdot.array([axode.steer_wheel(x, motion, 0.0)[0] for x in POSITIONS])


@pytest.mark.parametrize("present_angle", [0.0, 2.0, -9.0, 40.0])
def test_steering(present_angle):
    motion = overdot.with_derivatives(*RNG.normal(size=(3, 3)))
    x, y = POSITIONS[1]
    angle, speed = axode.steer_wheel(POSITIONS[1], motion, present_angle)
    assert angle.order == speed.order == 2
    assert abs(overdot.value(angle) - present_angle) <= np.pi / 2
    vx, vy, omega = motion
    for result, expected in (
        (speed * np.cos(angle), vx - y * omega),
        (speed * np.sin(angle), vy + x * omega),
    ):
        for k in range(3):
            assert overdot.derivative(result, k) == pytest.approx(overdot.derivative(expected, k))


def test_plain_motions():
    angle, speed = axode.steer_wheel([1, 0], [1, 1, 0], 3.0)
    assert isinstance(angle, float)
    assert (angle, speed) == (pytest.approx(np.pi * 5 / 4), pytest.approx(-np.sqrt(2)))
    assert axode.steer_wheel([1, 0], [1e-5, 0, 0], 0.7)[0] == 0.7  # too slow
    angle, _ = axode.steer_wheel([1, 0], [1e-5, 1e-5, 0], 0.7, min_speed=1e-6)
    assert angle == pytest.approx(np.pi / 4)
    angle, speed = axode.steer_wheel([1, 0], overdot.constant([1, 1, 0]), 0.0)
    assert overdot.value(angle) == pytest.approx(np.pi / 4)
    assert overdot.array([angle]).order == overdot.CONSTANT


def test_chassis_direction():
    motion = overdot.with_derivatives(*RNG.normal(size=(3, 3)))
    direction = axode.chassis_direction(POSITIONS, steer(motion))
    assert direction.order == 2
    expected = motion / np.linalg.norm(motion)
    sign = np.sign(overdot.value(direction) @ overdot.value(expected))  # backwards is possible
    for k in range(3):
        np.testing.assert_allclose(
            overdot.derivative(direction, k), sign * overdot.derivative(expected, k), atol=1e-10
        )
    ahead = axode.chassis_direction(POSITIONS, np.zeros(4))
    np.testing.assert_allclose(ahead, [1, 0, 0], atol=1e-15)
    constant = axode.chassis_direction(POSITIONS, overdot.constant(np.zeros(4)))
    assert constant.order == overdot.CONSTANT
    assert axode.chassis_direction([[0, 1], [0, -1]], [0, 0]) is None  # any point of the axis
    with pytest.raises(ValueError):
        axode.chassis_direction(POSITIONS.T, np.zeros(4))

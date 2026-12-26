"""Tests of the distances between capsules."""

import numpy as np
import pytest

import axode
import overdot
from derivatives import check_derivatives

RNG = np.random.default_rng(13)
ARM = axode.Capsule([0, 0, 0], [0, 0, 0.3], 0.05)
BALL = axode.Capsule([0.1, 0, 0], [0.1, 0, 0], 0.2)
NV = 4


def make_motion(seed):
    """The pose of a body as a function of time."""
    start, rate = np.random.default_rng(seed).normal(size=(2, 6))
    pose = axode.exp(start)
    pose[:3, 3] += [2 * seed, 0, 0]
    return lambda t: overdot.constant(pose) @ axode.exp(overdot.constant(rate) * np.sin(t))


def make_frame(pose, order):
    """A frame that moves with the first velocity of a system, which is one."""
    jacobian = np.zeros((6, NV))
    velocity = axode.velocity(pose)
    columns = [velocity, overdot.constant(jacobian[:, 0]), overdot.constant(jacobian[:, 0])]
    return axode.MovingFrame(
        overdot.truncate(pose, order), overdot.truncate(np.stack(columns, axis=1), order)
    )


def sample(capsule, pose, count=60):
    """Points on the axis of a capsule."""
    positions = np.linspace(0, 1, count)[:, None]
    points = (1 - positions) * capsule.a + positions * capsule.b
    return points @ pose[:3, :3].T + pose[:3, 3]


def test_capsule():
    assert repr(ARM) == "Capsule([0.0, 0.0, 0.0], [0.0, 0.0, 0.3], 0.05)"
    np.testing.assert_array_equal(ARM.b, [0, 0, 0.3])
    assert ARM.radius == 0.05
    points = RNG.normal(size=(50, 3)) * [1, 5, 1]
    capsule = axode.enclose_in_capsule(points)
    axis = capsule.b - capsule.a
    along = np.clip((points - capsule.a) @ axis / (axis @ axis), 0, 1)
    distances = np.linalg.norm(points - capsule.a - along[:, None] * axis, axis=1)
    assert np.all(distances <= capsule.radius * (1 + 1e-12))
    assert abs(axis[1]) > np.linalg.norm(axis[[0, 2]])
    with pytest.raises(ValueError):
        axode.enclose_in_capsule(np.zeros((0, 3)))
    with pytest.raises(ValueError):
        axode.enclose_in_capsule(points.T)


def test_distance_of_two_frames():
    poses = [make_motion(seed)(overdot.time(0.3, order=1)) for seed in (1, 2)]
    frames = [make_frame(pose, order=0) for pose in poses]
    result = axode.compute_distance(frames[0], ARM, frames[1], BALL)
    assert result.order == 0
    values = [overdot.value(pose) for pose in poses]
    differences = sample(ARM, values[0], 2000)[:, None] - sample(BALL, values[1], 1)[None]
    expected = np.min(np.linalg.norm(differences, axis=2)) - 0.25
    assert result.distance == pytest.approx(expected, abs=1e-6)
    assert np.linalg.norm(result.point_a - result.point_b) == pytest.approx(result.distance)
    assert result.jacobian.shape == (NV - 1,)
    assert result.obstacle_rate == 0


@pytest.mark.parametrize("moving_obstacle", [False, True])
def test_derivatives_of_distance(moving_obstacle):
    motions = [make_motion(seed) for seed in (1, 2)]
    still = overdot.constant(overdot.value(motions[1](overdot.time(0.3, order=0))))

    def compute(t):
        order = t.order
        t = overdot.time(overdot.value(t), order + 1)
        frame = make_frame(motions[0](t), order)
        obstacle = motions[1](t) if moving_obstacle else still
        return axode.compute_distance(frame, ARM, obstacle, BALL)

    check_derivatives(lambda t: compute(t).distance)
    check_derivatives(lambda t: compute(t).jacobian)
    result = compute(overdot.time(0.3, order=1))
    rate = overdot.value(result.jacobian)[0] + overdot.value(result.obstacle_rate)
    assert overdot.derivative(result.distance, 1) == pytest.approx(rate)
    assert (overdot.value(result.obstacle_rate) != 0) == moving_obstacle


def test_mistakes_with_distances():
    frame = make_frame(make_motion(1)(overdot.time(0, order=2)), order=1)
    pose = np.eye(4)
    with pytest.raises(TypeError, match=r"obstacle_pose is a plain array.*overdot\.constant"):
        axode.compute_distance(frame, ARM, pose, BALL)
    with pytest.raises(ValueError, match="order of obstacle_pose has to be at least 1"):
        axode.compute_distance(frame, ARM, overdot.value_only(pose), BALL)
    with pytest.raises(ValueError, match="no rigid transformation"):
        axode.compute_distance(frame, ARM, overdot.constant(np.diag([2, 1, 1, 1])), BALL)


def test_avoid_collision():
    jacobian = RNG.normal(size=NV)
    distance = axode.BodyDistance(0.1, jacobian, 0.3, point_a=[1, 2, 3])
    assert (distance.order, distance.distance, distance.obstacle_rate) == (0, 0.1, 0.3)
    np.testing.assert_array_equal(distance.point_a, [1, 2, 3])
    constraints = axode.LinearConstraints(1, NV)
    axode.avoid_collision(distance, 0.02, 10.0, constraints)
    np.testing.assert_allclose(constraints.matrix, [jacobian])
    np.testing.assert_allclose(constraints.lower, [-0.3 - 10 * (0.1 - 0.02)])
    np.testing.assert_array_equal(constraints.upper, [np.inf])

    moving = axode.BodyDistance(
        overdot.value_only(0.1), overdot.with_derivatives(jacobian, jacobian)
    )
    assert moving.order == 0
    moving = axode.BodyDistance(
        overdot.with_derivatives(0.1, 0.2), overdot.with_derivatives(jacobian, jacobian, jacobian)
    )
    assert moving.order == 1
    assert overdot.derivative(moving.distance, 1) == 0.2
    with pytest.raises(ValueError, match="order of distance has to be at least 1, but it is 0"):
        axode.avoid_collision(distance, 0.02, 10.0, axode.LinearConstraints(1, NV, order=1))

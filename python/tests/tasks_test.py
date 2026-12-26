"""Tests of tracking tasks."""

import numpy as np
import pytest

import axode
import overdot

RNG = np.random.default_rng(8)
NV = 7


@pytest.fixture
def frame():
    pose = axode.exp(overdot.with_derivatives(*RNG.normal(size=(3, 6))))
    return axode.MovingFrame(pose, overdot.with_derivatives(*RNG.normal(size=(3, 6, NV))))


@pytest.fixture
def task():
    return axode.TrackingTask(12, NV, order=1)


def moving(*shape):
    return overdot.with_derivatives(*RNG.normal(size=(3, *shape)))


def assert_equal(result, expected):
    """Compares numbers with one derivative."""
    assert result.order == 1
    for k in range(2):
        np.testing.assert_allclose(
            overdot.derivative(result, k), overdot.derivative(expected, k), atol=1e-13
        )


def test_append_and_clear(task):
    assert (task.rows, task.nv, task.order) == (0, NV, 1)
    parts = [(moving(n), moving(n, NV), moving(n)) for n in (2, 3)]
    for error, jacobian, reference_velocity in parts:
        task.append(error, jacobian, reference_velocity)
    assert task.rows == 5
    for result, expected in zip(
        (task.error, task.jacobian, task.reference_velocity), zip(*parts, strict=True), strict=False
    ):
        assert_equal(result, np.concatenate(expected))
    task.clear()
    assert task.rows == 0
    assert task.error.shape == (0,)


def test_plain_task():
    task = axode.TrackingTask(1, 2, order=0)
    task.append([0.1], [[1, 2]], reference_velocity=[3])
    np.testing.assert_array_equal(task.error, [0.1])
    np.testing.assert_array_equal(task.jacobian, [[1, 2]])
    np.testing.assert_array_equal(task.reference_velocity, [3])


def test_mistakes_with_append(task):
    with pytest.raises(ValueError, match="no room for more rows"):
        task.append(moving(13), moving(13, NV), moving(13))
    with pytest.raises(ValueError, match="one column per velocity"):
        task.append(moving(2), moving(2, 3), moving(2))
    with pytest.raises(TypeError, match="error is a plain array"):
        task.append([1.0], moving(1, NV), moving(1))
    assert task.rows == 0


def test_track_coordinates(task):
    x, jacobian, desired = moving(4), moving(4, NV), moving(4)
    axode.track_coordinates(x, jacobian, desired, task)
    assert_equal(task.error, x - desired)
    assert_equal(task.jacobian, jacobian)
    assert_equal(task.reference_velocity, overdot.dt(desired))
    axode.track_coordinates(x, jacobian, overdot.constant([1, 2, 3, 4]), task)
    np.testing.assert_array_equal(overdot.value(task.reference_velocity)[4:], 0)


def test_track_point(frame, task):
    desired = moving(3)
    axode.track_point(frame, desired, task)
    assert_equal(task.error, frame.pose[:3, 3] - desired)
    assert_equal(task.jacobian, frame.jacobian[:3])


def test_track_pose(frame, task):
    desired = axode.exp(moving(6))
    axode.track_pose(frame, desired, task)
    axode.track_orientation(frame, desired[:3, :3], task)
    relative = axode.inverse(desired) @ frame.pose
    assert_equal(task.error[:6], axode.pose_error(relative))
    assert_equal(task.error[6:], axode.pose_error(relative)[3:])
    assert_equal(task.jacobian[:6], axode.body_jacobian(frame))
    # The rate of change of the error is the relative velocity as long as the error is zero
    task.clear()
    axode.track_pose(axode.MovingFrame(desired, frame.jacobian), desired, task)
    assert_equal(task.error, overdot.constant(np.zeros(6)))
    assert_equal(task.reference_velocity, axode.body_twist(desired))


def test_track_direction(frame, task):
    axis, direction = np.array([0, 0, 2.0]), moving(3)
    axode.track_direction(frame, axis, direction, task)
    assert task.rows == 2
    now = overdot.value(frame.pose)[:3, 2]
    goal = overdot.value(direction) / np.linalg.norm(overdot.value(direction))
    error = overdot.value(task.error)
    assert np.linalg.norm(error) == pytest.approx(np.linalg.norm(now - goal))


def test_track_joints(task):
    error, reference_velocity = moving(NV), moving(NV)
    axode.track_joints(error, reference_velocity, task)
    assert_equal(task.error, error)
    assert_equal(task.reference_velocity, reference_velocity)
    assert_equal(task.jacobian, overdot.constant(np.eye(NV)))


def test_change_velocity(task):
    error, jacobian, reference_velocity = moving(4), moving(4, NV), moving(4)
    task.append(error, jacobian, reference_velocity)
    transformation = moving(NV, 3)
    result = axode.TrackingTask(4, 3, order=1)
    axode.change_velocity(task, transformation, result)
    assert_equal(result.error, error)
    assert_equal(result.jacobian, jacobian @ transformation)


def test_wrong_orders(frame, task):
    plain = np.eye(4)
    with pytest.raises(TypeError, match=r"overdot\.constant\(pose\).*pose_from_velocity"):
        axode.track_pose(frame, plain, task)
    with pytest.raises(TypeError, match="desired_position is a plain array"):
        axode.track_point(frame, [1, 2, 3], task)
    with pytest.raises(ValueError, match="order of desired_pose has to be at least 2, but it is 1"):
        axode.track_pose(frame, overdot.with_derivatives(plain, 0 * plain), task)
    with pytest.raises(ValueError, match="order of frame has to be at least 1, but it is 0"):
        axode.track_pose(axode.MovingFrame(plain, np.ones((6, NV))), overdot.constant(plain), task)
    with pytest.raises(ValueError, match="desired_pose is no rigid transformation"):
        axode.track_pose(frame, overdot.constant(np.diag([1, 1, 2, 1])), task)
    assert task.rows == 0

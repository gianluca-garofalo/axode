"""Tests of rotations, poses and twists."""

import numpy as np
import pytest

import axode
import overdot
from derivatives import check_derivatives

RNG = np.random.default_rng(1)
VECTOR = RNG.normal(size=3)
TWIST, OTHER_TWIST = RNG.normal(size=(2, 6))


def matrix_exponential(m):
    """The exponential of a matrix, which is computed from its series."""
    result = term = np.eye(len(m))
    for i in range(1, 60):
        term = term @ m / i
        result = result + term
    return result


ROTATION = matrix_exponential(axode.skew(VECTOR))
POSE = matrix_exponential(axode.hat(TWIST))


def moving_twist(t):
    return overdot.array([0.3 * t, np.sin(t), 0.2, 0.4 * t, 0.1 + t * t, -0.3 * np.cos(t)])


def moving_pose(t):
    return axode.exp(moving_twist(t))


def test_make_pose():
    pose = axode.make_pose([1, 2, 3], ROTATION)
    np.testing.assert_array_equal(pose[:3, 3], [1, 2, 3])
    np.testing.assert_array_equal(pose[:3, :3], ROTATION)
    np.testing.assert_array_equal(pose[3], [0, 0, 0, 1])
    np.testing.assert_array_equal(axode.make_pose(), np.eye(4))
    np.testing.assert_array_equal(axode.make_pose([1, 2, 3])[:3, :3], np.eye(3))
    np.testing.assert_array_equal(axode.make_pose(rotation=ROTATION)[:3, 3], [0, 0, 0])
    with pytest.raises(ValueError, match="no rigid transformation"):
        axode.make_pose(rotation=2 * ROTATION)
    with pytest.raises(ValueError, match=r"shape \(3, 3\), but the shape is \(3,\)"):
        axode.make_pose([1, 2, 3], [1, 2, 3])


# Rotations from files are often too inexact, also elsewhere:
# https://github.com/bdaiinstitute/spatialmath-python/issues/6
def test_rounded_rotation():
    rounded = np.round(ROTATION, 3)
    with pytest.raises(ValueError, match="no rigid transformation"):
        axode.make_pose(rotation=rounded)
    pose = axode.make_pose(rotation=axode.exp(axode.log(rounded)))
    np.testing.assert_allclose(pose[:3, :3], ROTATION, atol=2e-3)


# The axes of three markers formed a left-handed frame, a sign was wrong, and a quaternion was zero:
# https://stackoverflow.com/questions/46762898
# https://robotics.stackexchange.com/questions/24480
# https://stackoverflow.com/questions/41156626
# Others return an angle without any notice: https://github.com/scipy/scipy/issues/17324
def test_what_is_no_rotation():
    mirrored, exchanged = ROTATION * [1, 1, -1], ROTATION[:, [1, 0, 2]]
    matrices = [mirrored, exchanged, 2 * ROTATION, np.zeros((3, 3)), np.nan * ROTATION]
    for matrix in matrices + [overdot.constant(m) for m in matrices]:
        for function in [axode.log, axode.quaternion_from_rotation, axode.rotation_error]:
            with pytest.raises(ValueError, match="no rotation"):
                function(matrix)
        with pytest.raises(ValueError, match="no rotation"):
            axode.angular_velocity(matrix, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="no rotation"):
        axode.log(POSE * [1, -1, 1, 1])
    unnormalized_axis = np.append(np.cos(0.4), np.sin(0.4) * np.array([1, 1, 0]))
    for q in [[1, 1, 0, 0], [0, 0, 0, 0], [np.nan, 0, 0, 1], unnormalized_axis]:
        with pytest.raises(ValueError, match="length of the quaternion has to be 1"):
            axode.rotation_from_quaternion(q)
        with pytest.raises(ValueError, match="length of the quaternion has to be 1"):
            axode.angular_velocity(q, np.zeros(4))
    axode.rotation_from_quaternion([0.71, 0, 0.71, 0])  # rounded


# One number that was typed wrongly: https://robotics.stackexchange.com/questions/12103
def test_wrong_poses_are_named():
    wrong = POSE.copy()
    wrong[0, 1] += 0.1
    for kind in (np.array, overdot.constant):
        for function, *others in [
            (axode.adjoint,),
            (axode.compose, POSE),
            (axode.inverse,),
            (axode.map_point, VECTOR),
            (axode.map_twist, TWIST),
            (axode.map_wrench, TWIST),
            (axode.pose_error,),
        ]:
            with pytest.raises(ValueError, match="no rigid transformation"):
                function(kind(wrong), *map(kind, others))
        with pytest.raises(ValueError, match="bc is no rigid transformation"):
            axode.compose(kind(POSE), kind(wrong))


def test_make_pose_with_derivatives():
    position = overdot.with_derivatives([1, 2, 3], [4, 5, 6])
    pose = axode.make_pose(position, overdot.constant(ROTATION))
    np.testing.assert_array_equal(overdot.derivative(pose, 1)[:3, 3], [4, 5, 6])
    np.testing.assert_array_equal(overdot.derivative(axode.make_pose(position), 1)[:3, :3], 0)
    with pytest.raises(TypeError, match=r"overdot\.constant"):
        axode.make_pose(position, ROTATION)


def test_exp():
    np.testing.assert_allclose(axode.exp(VECTOR), ROTATION, atol=1e-14)
    np.testing.assert_allclose(axode.exp(TWIST), POSE, atol=1e-14)
    np.testing.assert_array_equal(axode.exp([0, 0, 0]), np.eye(3))
    turn_about_p = axode.exp(np.append(np.cross([4, 5, 6], VECTOR), VECTOR))
    np.testing.assert_allclose(turn_about_p[:3, :3], ROTATION, atol=1e-14)
    np.testing.assert_allclose(turn_about_p @ [4, 5, 6, 1], [4, 5, 6, 1], atol=1e-13)
    check_derivatives(lambda t: axode.exp(moving_twist(t)))
    check_derivatives(lambda t: axode.exp(moving_twist(t)[3:]))
    with pytest.raises(ValueError, match=r"shape \(3,\)"):
        axode.exp([1, 2])


def test_log():
    np.testing.assert_allclose(axode.log(ROTATION), VECTOR)
    np.testing.assert_allclose(axode.log(POSE), TWIST)
    check_derivatives(lambda t: axode.log(moving_pose(t)))
    with pytest.raises(ValueError, match="last row"):
        axode.log(np.ones((4, 4)))


def test_interpolate():
    end = POSE @ axode.exp(OTHER_TWIST)
    np.testing.assert_allclose(axode.interpolate(POSE, end, 0), POSE, atol=1e-14)
    np.testing.assert_allclose(axode.interpolate(POSE, end, 1.0), end, atol=1e-13)
    np.testing.assert_allclose(
        axode.interpolate(POSE, end, 0.3), POSE @ axode.exp(0.3 * OTHER_TWIST), atol=1e-13
    )
    check_derivatives(lambda t: axode.interpolate(POSE, end, np.sin(t)))
    with pytest.raises(ValueError, match="start is no rigid transformation"):
        axode.interpolate(2.0 * np.diag([1, 1, 1, 0.5]), end, 0.3)


def test_interpolate_between_moving_poses():
    end = overdot.constant(POSE @ axode.exp(OTHER_TWIST))
    check_derivatives(lambda t: axode.interpolate(moving_pose(t), end, np.sin(t)))
    check_derivatives(lambda t: axode.interpolate(moving_pose(t), end, 0.3))
    check_derivatives(lambda t: axode.interpolate(end, moving_pose(t), 0.3))
    start = moving_pose(overdot.time(0.4, order=2))
    result = axode.interpolate(start, end, 0.3)
    expected = axode.interpolate(overdot.value(start), overdot.value(end), 0.3)
    np.testing.assert_allclose(overdot.value(result), expected, atol=1e-13)
    with pytest.raises(TypeError, match=r"overdot\.constant"):
        axode.interpolate(start, POSE, 0.3)


def test_mean_pose():
    small = 0.1 * OTHER_TWIST[3:]
    poses = [axode.make_pose(p, axode.exp(x)) for p, x in [(VECTOR, small), (0 * VECTOR, -small)]]
    np.testing.assert_allclose(axode.mean_pose(poses), axode.make_pose(VECTOR / 2), atol=1e-14)
    np.testing.assert_allclose(
        axode.mean_pose(poses, weights=[3, 1]),
        axode.make_pose(0.75 * VECTOR, axode.exp(0.5 * small)),
        atol=1e-14,
    )
    with pytest.raises(ValueError, match="one weight per pose"):
        axode.mean_pose(poses, [1.0])
    with pytest.raises(ValueError, match=r"\(4, 4\)"):
        axode.mean_pose([np.eye(4), np.eye(3)])
    with pytest.raises(TypeError):
        axode.mean_pose(3)


def test_compose_and_inverse():
    other = axode.exp(OTHER_TWIST)
    np.testing.assert_allclose(axode.compose(POSE, other), POSE @ other, atol=1e-14)
    np.testing.assert_allclose(axode.inverse(POSE), np.linalg.inv(POSE), atol=1e-14)
    check_derivatives(lambda t: axode.compose(moving_pose(t), overdot.constant(other)))
    check_derivatives(lambda t: axode.inverse(moving_pose(t)))
    with pytest.raises(TypeError, match=r"overdot\.constant"):
        axode.compose(moving_pose(overdot.time(0, 1)), other)


def test_map_point():
    np.testing.assert_allclose(axode.map_point(POSE, VECTOR), (POSE @ [*VECTOR, 1])[:3])


def test_map_twist_and_wrench():
    twist = axode.map_twist(POSE, OTHER_TWIST)
    np.testing.assert_allclose(
        axode.hat(twist), POSE @ axode.hat(OTHER_TWIST) @ np.linalg.inv(POSE), atol=1e-13
    )
    np.testing.assert_allclose(axode.adjoint(POSE) @ OTHER_TWIST, twist)
    wrench = RNG.normal(size=6)
    assert axode.map_wrench(POSE, wrench) @ twist == pytest.approx(wrench @ OTHER_TWIST)
    np.testing.assert_allclose(
        axode.adjoint(axode.inverse(POSE)).T @ wrench, axode.map_wrench(POSE, wrench)
    )


def test_errors():
    angle = np.linalg.norm(VECTOR)
    error = 2 * np.sin(angle / 2) * VECTOR / angle
    np.testing.assert_allclose(axode.rotation_error(ROTATION), error)
    pose = axode.make_pose([1, 2, 3], ROTATION)
    np.testing.assert_allclose(axode.pose_error(pose), [*(ROTATION.T @ [1, 2, 3]), *error])


def test_angular_velocity():
    rotation = axode.exp(moving_twist(overdot.time(0.3, 1))[3:])
    value, rate = overdot.value(rotation), overdot.derivative(rotation, 1)
    omega = axode.angular_velocity(value, rate)
    np.testing.assert_allclose(axode.skew(omega) @ value, rate, atol=1e-14)

    q = axode.quaternion_from_rotation(rotation)
    q_rate = overdot.derivative(q, 1)
    np.testing.assert_allclose(axode.angular_velocity(overdot.value(q), q_rate), omega)
    np.testing.assert_allclose(axode.quaternion_rate(overdot.value(q), omega), q_rate)


def test_quaternions():
    angle = np.linalg.norm(VECTOR)
    q = np.array([np.cos(angle / 2), *(np.sin(angle / 2) * VECTOR / angle)])
    np.testing.assert_allclose(axode.quaternion_from_rotation(ROTATION), q)
    np.testing.assert_allclose(axode.rotation_from_quaternion(q), ROTATION)

    psi = np.tan(angle / 4) * VECTOR / angle
    np.testing.assert_allclose(axode.mrp_from_quaternion(q), psi)
    np.testing.assert_allclose(axode.quaternion_from_mrp(psi), q)


def test_euler_rate_matrix():
    axes = (2, 1, 0)
    angles = overdot.with_derivatives([0.3, -0.4, 0.5], [1.0, 2.0, 3.0])
    rotation = np.eye(3)
    for angle, axis in zip(angles, axes, strict=True):
        turn = axode.exp(angle * overdot.constant(np.eye(3)[axis]))
        rotation = turn if axis == 2 else rotation @ turn
    omega = axode.angular_velocity(overdot.value(rotation), overdot.derivative(rotation, 1))
    matrix = axode.euler_rate_matrix(overdot.value(angles), *axes)
    np.testing.assert_allclose(matrix @ [1, 2, 3], omega)
    with pytest.raises(ValueError, match="axis has to be 0, 1 or 2"):
        axode.euler_rate_matrix([0, 0, 0], 0, 1, 3)


def test_algebra_of_twists():
    np.testing.assert_allclose(axode.skew(VECTOR) @ [1, 2, 3], np.cross(VECTOR, [1, 2, 3]))
    np.testing.assert_allclose(axode.unskew(axode.skew(VECTOR)), VECTOR)
    hat = axode.hat(TWIST)
    np.testing.assert_array_equal(hat[:3, :3], axode.skew(TWIST[3:]))
    np.testing.assert_array_equal(hat[:, 3], [*TWIST[:3], 0])
    np.testing.assert_allclose(axode.vee(hat), TWIST)

    other = axode.hat(OTHER_TWIST)
    bracket = axode.cross_motion(TWIST, OTHER_TWIST)
    np.testing.assert_allclose(axode.hat(bracket), hat @ other - other @ hat, atol=1e-14)
    np.testing.assert_allclose(axode.cross_motion_matrix(TWIST) @ OTHER_TWIST, bracket)
    wrench = RNG.normal(size=6)
    assert axode.cross_force(TWIST, wrench) @ OTHER_TWIST == pytest.approx(-wrench @ bracket)


@pytest.mark.parametrize(
    "function",
    [
        lambda t: axode.map_point(moving_pose(t), overdot.array([t, 1, 2])),
        lambda t: axode.map_twist(moving_pose(t), moving_twist(2 * t)),
        lambda t: axode.map_wrench(moving_pose(t), moving_twist(2 * t)),
        lambda t: axode.adjoint(moving_pose(t)),
        lambda t: axode.rotation_error(moving_pose(t)[:3, :3]),
        lambda t: axode.pose_error(moving_pose(t)),
        lambda t: axode.quaternion_from_rotation(moving_pose(t)[:3, :3]),
        lambda t: axode.rotation_from_quaternion(axode.quaternion_from_mrp(moving_twist(t)[:3])),
        lambda t: axode.mrp_from_quaternion(axode.quaternion_from_mrp(moving_twist(t)[:3])),
        lambda t: axode.quaternion_rate(moving_twist(t)[:4], moving_twist(t)[3:]),
        lambda t: axode.euler_rate_matrix(moving_twist(t)[:3], 2, 1, 0),
        lambda t: axode.skew(moving_twist(t)[:3]),
        lambda t: axode.unskew(moving_pose(t)[:3, :3]),
        lambda t: axode.hat(moving_twist(t)),
        lambda t: axode.vee(moving_pose(t)),
        lambda t: axode.cross_motion(moving_twist(t), moving_twist(2 * t)),
        lambda t: axode.cross_force(moving_twist(t), moving_twist(2 * t)),
        lambda t: axode.cross_motion_matrix(moving_twist(t)),
    ],
)
def test_derivatives(function):
    check_derivatives(function, tolerance=1e-6)


def test_results_do_not_share_memory():
    pose = np.eye(4)
    composed = axode.compose(pose, pose)
    composed[0, 3] = 1
    np.testing.assert_array_equal(pose, np.eye(4))

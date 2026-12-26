"""Tests of constraints and costs for solvers of quadratic programs."""

import numpy as np
import pytest

import axode
import overdot

RNG = np.random.default_rng(12)
NV = 5
INF = np.inf


def moving(*shape, order=1):
    return overdot.with_derivatives(*RNG.normal(size=(order + 1, *shape)))


def make_frame(order=0, nv=NV):
    """A frame with a random motion."""
    numbers = [RNG.normal(size=(order + 1, 6)), RNG.normal(size=(order + 1, 6, nv))]
    pose, jacobian = (overdot.with_derivatives(*x) for x in numbers)
    pose = axode.exp(pose)
    if order == 0:
        pose, jacobian = overdot.value(pose), overdot.value(jacobian)
    return axode.MovingFrame(pose, jacobian)


def assert_constraints(constraints, matrix, lower, upper):
    """Compares plain constraints with the expected ones."""
    np.testing.assert_allclose(constraints.matrix, matrix, atol=1e-13)
    np.testing.assert_allclose(constraints.lower, lower, atol=1e-13)
    np.testing.assert_allclose(constraints.upper, upper, atol=1e-13)


def test_general_constraints():
    a, b = RNG.normal(size=(2, NV)), np.array([0.3, 0.4])
    no_bound = [INF, INF]
    constraints = axode.LinearConstraints(8, NV)
    assert (constraints.rows, constraints.num_variables, constraints.order) == (0, NV, 0)
    axode.add_equality(a, b, constraints)
    axode.add_lower_bound(a, b, constraints)
    axode.add_upper_bound(a, b, constraints)
    axode.add_bounds(a, -b, b, constraints)
    assert constraints.rows == 8
    assert_constraints(
        constraints,
        np.concatenate([a, a, a, a]),
        np.concatenate([b, b, np.negative(no_bound), -b]),
        np.concatenate([b, no_bound, b, b]),
    )
    with pytest.raises(ValueError, match=r"no room for more rows; has clear\(\) been called"):
        axode.add_equality(a, b, constraints)
    constraints.clear()
    assert constraints.rows == 0
    assert constraints.matrix.shape == (0, NV)
    with pytest.raises(
        ValueError, match="add_equality: the matrix has size 2 x 4 instead of 2 x 5"
    ):
        axode.add_equality(a[:, 1:], b, constraints)
    with pytest.raises(ValueError):
        axode.add_equality(a, b[1:], constraints)
    with pytest.raises(TypeError):  # the constraints are missing
        axode.add_equality(a, b)


def test_limits_of_variables():
    constraints = axode.LinearConstraints(4, NV)
    axode.limit_variables([-1, -INF, -INF], [2, INF, 3], 1, constraints)
    assert_constraints(constraints, np.eye(NV)[[1, 3]], [-1, -INF], [2, 3])
    with pytest.raises(TypeError):
        axode.limit_variables([-1], [1], -1, constraints)


def test_motion_limits():
    q, v = RNG.normal(size=(2, NV))
    lower, upper = np.array([-1, -INF, -2, -INF, -3]), np.array([1, INF, INF, 2, 3])
    fastest = np.array([INF, INF, 0.5, 100, 3])
    q[1] = np.nan  # belongs to no coordinate
    rows = [0, 2, 3, 4]
    constraints = axode.LinearConstraints(NV, NV)
    axode.limit_motion(q, lower, upper, fastest, 10.0, constraints)
    expected = [np.clip(10 * (limit - q), -fastest, fastest)[rows] for limit in (lower, upper)]
    assert_constraints(constraints, np.eye(NV)[rows], *expected)
    with pytest.raises(ValueError, match="limit_motion: the vector of velocity limits has size 2"):
        axode.limit_motion(q, lower, upper, [1, 2], 10.0, constraints)

    constraints = axode.LinearConstraints(NV, NV, order=1)
    unlimited = np.full(NV, INF)
    motion = overdot.with_derivatives(q, v)
    axode.limit_motion(motion, lower, upper, unlimited, 10.0, constraints)
    assert constraints.lower.order == 1
    np.testing.assert_allclose(
        overdot.derivative(constraints.lower, 1)[[0, 1, 3]], -10 * v[[0, 2, 4]]
    )
    with pytest.raises(TypeError, match="positions is a plain array"):
        axode.limit_motion(q, lower, upper, unlimited, 10.0, constraints)


@pytest.mark.parametrize("order", [0, 1])
def test_largest_violation(order):
    constraints = axode.LinearConstraints(2, 2, order=order)
    bounds = (overdot.constant(x) for x in (np.eye(2), [-1, -INF], [1, 2]))
    axode.add_bounds(*bounds, constraints)
    assert axode.largest_violation(constraints, [0.5, -7]) == 0
    assert axode.largest_violation(constraints, [-1.5, 2.25]) == 0.5
    assert axode.largest_violation(constraints, [np.nan, 0]) == INF
    with pytest.raises(ValueError, match="largest_violation: the vector of variables has size 3"):
        axode.largest_violation(constraints, [1, 2, 3])


@pytest.mark.parametrize("gain", [3.0, np.diag([1.0, 2.0, 3.0])])
def test_follow_reference(gain):
    error, jacobian, velocity = RNG.normal(size=3), RNG.normal(size=(3, NV)), RNG.normal(size=3)
    task = axode.TrackingTask(3, NV, order=0)
    task.append(error, jacobian, velocity)
    constraints = axode.LinearConstraints(6, NV)
    axode.follow_reference(task, gain, constraints)
    axode.keep_at_rest(jacobian, constraints)
    value = np.concatenate([velocity - gain * np.eye(3) @ error, np.zeros(3)])
    assert_constraints(constraints, np.concatenate([jacobian, jacobian]), value, value)
    with pytest.raises(ValueError, match="order of task has to be at least 1, but it is 0"):
        axode.follow_reference(task, gain, axode.LinearConstraints(3, NV, order=1))
    with pytest.raises(TypeError, match="expected a number, but got str_"):
        axode.follow_reference(task, np.array(["3.0"])[0], constraints)  # like one from a file


def test_rolling_wheel():
    """The velocity of a wheel that rolls fulfills the constraint, and others do not."""
    radius, angle = 0.4, 0.3
    axis = np.array([-np.sin(angle), np.cos(angle), 0])  # horizontal, so the wheel is upright
    pose = axode.make_pose([1, 2, radius], axode.exp([0, 0, angle]))
    frame = axode.MovingFrame(pose, np.eye(6))  # the variables are its velocity
    constraints = axode.LinearConstraints(6, 6)
    axode.roll_wheel(frame, [0, 3, 0], radius, constraints)
    assert constraints.rows == 3
    np.testing.assert_array_equal(constraints.lower, 0)
    np.testing.assert_array_equal(constraints.upper, 0)
    heading = np.cross(axis, [0, 0, 1])
    rolling = np.concatenate([2.0 * radius * heading, 2.0 * axis])
    turning = np.array([0, 0, 0, 0, 0, 1.0])
    np.testing.assert_allclose(constraints.matrix @ rolling, 0, atol=1e-15)
    np.testing.assert_allclose(constraints.matrix @ turning, 0, atol=1e-15)
    assert np.linalg.norm(constraints.matrix @ [*axis, 0, 0, 0]) > 0.5  # it slips to the side
    assert np.linalg.norm(constraints.matrix @ [*heading, 0, 0, 0]) > 0.5

    flat = axode.MovingFrame(axode.make_pose(), np.eye(6))
    with pytest.raises(axode.SingularityError, match="flat"):
        axode.roll_wheel(flat, [0, 0, 1], radius, constraints)
    assert constraints.rows == 3
    axode.roll_wheel(flat, [0, 0, 1], radius, constraints, normal=[1, 0, 0])
    assert constraints.rows == 6


def test_rolling_ball():
    frame = make_frame(order=1)
    constraints = axode.LinearConstraints(3, NV, order=1)
    normal = np.array([0, 0.6, 0.8])
    axode.roll_ball(frame, 0.2, constraints, normal=2 * normal)
    arm = overdot.constant(axode.skew(-0.2 * normal))
    expected = frame.jacobian[:3] - arm @ frame.jacobian[3:]
    # The velocity of the contact point is zero, no matter along which axes
    for k in range(2):
        result = overdot.derivative(constraints.matrix, k)
        np.testing.assert_allclose(
            result.T @ result, overdot.derivative(expected, k).T @ overdot.derivative(expected, k)
        )


def test_constraints_from_others():
    a, bound = moving(2, 3), moving(2)
    small = axode.LinearConstraints(2, 3, order=1)
    axode.add_upper_bound(a, bound, small)
    a0, a1 = overdot.value(a), overdot.derivative(a, 1)
    b0, b1 = overdot.value(bound), overdot.derivative(bound, 1)

    large = axode.LinearConstraints(2, NV)
    axode.add_constraints(small, 1, large)
    padding = np.zeros((2, 1))
    assert_constraints(large, np.concatenate([padding, a0, padding], axis=1), [-INF, -INF], b0)

    large.clear()
    x = RNG.normal(size=3)
    axode.differentiate(small, x, 10.0, 2, large)
    upper = b1 - a1 @ x + 10 * (b0 - a0 @ x)
    matrix = np.concatenate([padding, padding, a0], axis=1)
    assert_constraints(large, matrix, [-INF, -INF], upper)

    large.clear()
    transformation, offset = RNG.normal(size=(3, NV)), RNG.normal(size=3)
    axode.substitute(small, transformation, offset, 0, large)
    assert_constraints(large, a0 @ transformation, [-INF, -INF], b0 - a0 @ offset)
    with pytest.raises(ValueError, match="order of constraints has to be at least 1, but it is 0"):
        axode.differentiate(axode.LinearConstraints(2, 3), x, 10.0, 0, large)


def test_friction():
    axes = axode.exp([0.1, 0.2, 0.3])
    constraints = axode.LinearConstraints(5, 5)
    axode.limit_contact_force(2, constraints, friction=0.5, axes=axes, max_force=100.0)
    assert constraints.rows == 5
    np.testing.assert_array_equal(constraints.matrix[:, :2], 0)

    def is_allowed(force):
        values = constraints.matrix[:, 2:] @ (axes @ force)
        return bool(np.all((constraints.lower <= values) & (values <= constraints.upper)))

    assert is_allowed([0, 0, 10])
    assert is_allowed([0, 0, 99])
    assert not is_allowed([0, 0, 101])
    assert not is_allowed([0, 0, -1])
    for direction in ([1, 0], [0, 1], [-1, 0], [0, -1]):  # to the edges of the pyramid
        assert is_allowed([*(4.99 * np.array(direction)), 10])
        assert not is_allowed([*(5.01 * np.array(direction)), 10])
    assert not is_allowed([3.5, 3.5, 10])

    simple = axode.LinearConstraints(9, 3)
    axode.limit_contact_force(0, simple, friction=0.5, sides=8)
    assert simple.rows == 9
    assert simple.upper[-1] == INF
    with pytest.raises(ValueError, match="friction"):
        axode.limit_contact_force(0, simple, friction=-1)
    with pytest.raises(TypeError):  # it needs a name
        axode.limit_contact_force(0, simple, 0.5)


def test_wrenches():
    points, forces = RNG.normal(size=(4, 3)), RNG.normal(size=(4, 3))
    center = np.array([1, 2, 3])
    matrix = axode.resultant_wrench_matrix(points, center)
    moment = np.cross(points - center, forces).sum(axis=0)
    np.testing.assert_allclose(matrix @ forces.ravel(), [*forces.sum(axis=0), *moment], atol=1e-14)
    with pytest.raises(ValueError):
        axode.resultant_wrench_matrix(points.T, center)

    # The center of pressure of forces that act in a plane
    points[:, 2], forces[:, 2] = 0, [1, 2, 3, 4]
    wrench = axode.resultant_wrench_matrix(points, np.zeros(3)) @ forces.ravel()
    expected = forces[:, 2] @ points / 10
    np.testing.assert_allclose(axode.zero_moment_point(wrench), expected, atol=1e-14)
    at_center = axode.resultant_wrench_matrix(points, [5, 6, 0]) @ forces.ravel()
    np.testing.assert_allclose(axode.zero_moment_point(at_center, [5, 6, 0]), expected, atol=1e-14)
    assert axode.zero_moment_point(np.zeros(6)) is None
    assert axode.zero_moment_point([0, 0, 1, 0, 0, 0], normal=[1, 0, 0]) is None


def test_quadratic_cost():
    cost = axode.QuadraticCost(NV)
    assert cost.num_variables == NV
    matrix, target, weights = RNG.normal(size=(3, 2)), RNG.normal(size=3), np.array([1, 2, 3])
    cost.add_least_squares(matrix, target, weights, first_variable=1)
    cost.add_deviation([0.5, 0.6], 4.0, 3)

    def evaluate(x):
        squares = weights @ (matrix @ x[1:3] - target) ** 2 + 4 * np.sum((x[3:] - [0.5, 0.6]) ** 2)
        return squares / 2

    x = RNG.normal(size=NV)
    result = x @ cost.hessian @ x / 2 + cost.gradient @ x
    assert result == pytest.approx(evaluate(x) - evaluate(np.zeros(NV)))
    np.testing.assert_array_equal(cost.hessian, cost.hessian.T)

    before = cost.hessian
    cost.clear()
    np.testing.assert_array_equal(cost.hessian, 0)
    np.testing.assert_array_equal(cost.gradient, 0)
    assert np.any(before != 0)
    cost.add_least_squares(moving(2, NV), moving(2), 1.0)  # only the values matter
    with pytest.raises(ValueError):
        cost.add_least_squares(matrix, target, weights, first_variable=4)
    with pytest.raises(ValueError):
        cost.add_deviation([1, 2], [1, 2, 3])


def test_wrong_orders():
    for order in (-1, 5):
        with pytest.raises(ValueError, match=f"between 0 and 4, but it is {order}"):
            axode.LinearConstraints(1, 1, order=order)
    with pytest.raises(TypeError):
        axode.LinearConstraints(-1, 1)
    with pytest.raises(TypeError, match="jacobian is a plain array"):
        axode.keep_at_rest(np.eye(NV), axode.LinearConstraints(NV, NV, order=2))

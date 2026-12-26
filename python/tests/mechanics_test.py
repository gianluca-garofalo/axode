"""Tests of moving frames, equations of motion and changes of coordinates."""

import numpy as np
import pytest

import axode
import overdot
from derivatives import check_derivatives
from robots import make_floating_robot

RNG = np.random.default_rng(7)
NV = 7


def make_equation(order=0):
    """An equation of motion whose Coriolis matrix fits to the mass matrix."""
    root = [RNG.normal(size=(NV, NV)) + 3 * np.eye(NV)]
    root += [RNG.normal(size=(NV, NV)) for _ in range(order + 1)]
    root = overdot.with_derivatives(*root)
    mass_matrix = root @ root.T
    skew = overdot.with_derivatives(*(x - x.T for x in RNG.normal(size=(order + 1, NV, NV))))
    coriolis_matrix = 0.5 * overdot.dt(mass_matrix) + skew
    gravity_torques = overdot.with_derivatives(*RNG.normal(size=(order + 1, NV)))
    matrices = [overdot.truncate(mass_matrix, order), coriolis_matrix, gravity_torques]
    return axode.EquationOfMotion(*(x if order else overdot.value(x) for x in matrices))


def make_matrix(rows, cols, order):
    return overdot.with_derivatives(*RNG.normal(size=(order + 1, rows, cols)))


def make_frame(order, nv=NV):
    pose = axode.exp(overdot.with_derivatives(*RNG.normal(size=(order + 1, 6))))
    return axode.MovingFrame(pose, make_matrix(6, nv, order))


# --- Moving frames -------------------------------------------------------------------------------


def test_moving_frame():
    pose, jacobian = axode.exp(RNG.normal(size=6)), RNG.normal(size=(6, 3))
    frame = axode.MovingFrame(pose, jacobian)
    assert frame.order == 0
    np.testing.assert_array_equal(frame.pose, pose)
    np.testing.assert_array_equal(frame.jacobian, jacobian)
    frame = axode.MovingFrame(overdot.constant(pose), overdot.with_derivatives(jacobian, jacobian))
    assert frame.order == 1
    np.testing.assert_array_equal(overdot.derivative(frame.jacobian, 1), jacobian)
    with pytest.raises(ValueError, match="pose is no rigid transformation"):
        axode.MovingFrame(np.diag([1, 1, 2, 1]), jacobian)
    with pytest.raises(ValueError, match=r"shape \(6, n\), but the shape is \(3, 6\)"):
        axode.MovingFrame(pose, jacobian.T)


def test_body_jacobian():
    frame = make_frame(1)
    rotation = frame.pose[:3, :3]
    expected = np.concatenate([rotation.T @ frame.jacobian[:3], rotation.T @ frame.jacobian[3:]])
    result = axode.body_jacobian(frame)
    np.testing.assert_allclose(overdot.derivative(result, 1), overdot.derivative(expected, 1))


def chain(q):
    """A chain of two frames that move with ``q``, and the pose of the last one."""

    def frame(axis, joint):
        zeros = np.zeros((6, 2))
        zeros[3 + axis, joint] = 1
        turn = axode.exp(q[joint] * overdot.constant(np.eye(3)[axis]))
        return axode.MovingFrame(
            axode.make_pose(overdot.constant([0, 0, 0]), turn), overdot.constant(zeros)
        )

    tool = overdot.constant(axode.make_pose([0.1, 0.2, 0.3]))
    first = axode.compose(frame(2, 0), tool)
    second = axode.compose(first, axode.compose(frame(1, 1), tool))
    return first, second


def test_compose_and_inverse():
    v = np.array([0.7, -0.3])
    q = overdot.with_derivatives([0.4, 0.9], v)
    first, second = chain(q)
    for frame in (first, second, axode.inverse(second)):
        velocity = overdot.value(axode.velocity(frame.pose))
        np.testing.assert_allclose(overdot.value(frame.jacobian) @ v, velocity, atol=1e-14)
    back = axode.compose(axode.inverse(first), second)  # a rotation about y, and the tool
    np.testing.assert_allclose(
        overdot.value(back.pose)[:3, 3], axode.exp([0, 0.9, 0]) @ [0.1, 0.2, 0.3]
    )
    np.testing.assert_allclose(overdot.value(back.jacobian)[:, 0], 0, atol=1e-14)

    turned = axode.compose(overdot.constant(axode.make_pose(rotation=axode.exp([1, 0, 0]))), second)
    np.testing.assert_allclose(
        overdot.value(turned.jacobian)[:3],
        axode.exp([1, 0, 0]) @ overdot.value(second.jacobian)[:3],
    )


def test_composition_with_a_plain_pose():
    pose = np.eye(4)
    assert axode.compose(make_plain_frame(), pose).order == 0  # nothing is said about derivatives
    with pytest.raises(TypeError, match=r"bc is a plain array.*overdot\.constant"):
        axode.compose(make_frame(1), pose)
    with pytest.raises(TypeError, match="ab is a plain array"):
        axode.compose(pose, make_frame(1))
    with pytest.raises(ValueError, match="bc moves, so its Jacobian is needed"):
        axode.compose(make_frame(1), overdot.with_derivatives(pose, 0 * pose))
    with pytest.raises(ValueError, match="same number of time derivatives"):
        axode.compose(make_frame(1), make_frame(2))


def make_plain_frame():
    return axode.MovingFrame(np.eye(4), np.ones((6, NV)))


def test_velocities():
    pose = axode.exp(overdot.with_derivatives(*RNG.normal(size=(3, 6))))
    velocity, twist = axode.velocity(pose), axode.body_twist(pose)
    assert velocity.order == twist.order == 1
    value, rate = overdot.value(pose), overdot.derivative(pose, 1)
    np.testing.assert_allclose(overdot.value(velocity)[:3], rate[:3, 3])
    np.testing.assert_allclose(value @ axode.hat(overdot.value(twist)), rate, atol=1e-14)
    np.testing.assert_allclose(
        overdot.value(velocity)[3:], value[:3, :3] @ overdot.value(twist)[3:], atol=1e-14
    )

    again = axode.pose_from_velocity(value, velocity)
    assert again.order == 2
    np.testing.assert_allclose(
        overdot.derivative(again, 2), overdot.derivative(pose, 2), atol=1e-13
    )
    assert axode.pose_from_velocity(value, np.ones(6)).order == 1
    with pytest.raises(ValueError, match="order of pose has to be at least 1"):
        axode.velocity(overdot.value_only(value))
    with pytest.raises(TypeError, match="pose is a plain array"):
        axode.velocity(value)
    with pytest.raises(ValueError, match="no rigid transformation"):
        axode.pose_from_velocity(np.diag([2, 1, 1, 1]), np.ones(6))


# --- Equations of motion -------------------------------------------------------------------------


def test_equation_of_motion():
    m, c, g = 2 * np.eye(3), np.ones((3, 3)), np.arange(3.0)
    equation = axode.EquationOfMotion(m, c, gravity_torques=g)
    assert equation.order == 0
    np.testing.assert_array_equal(equation.mass_matrix, m)
    np.testing.assert_array_equal(equation.coriolis_matrix, c)
    np.testing.assert_array_equal(equation.gravity_torques, g)
    m[0, 0] = 0
    assert equation.mass_matrix[0, 0] == 2

    moving = overdot.with_derivatives(m, c, c)
    equation = axode.EquationOfMotion(moving, overdot.constant(c), overdot.constant(g))
    assert equation.order == 2
    assert axode.EquationOfMotion(*map(overdot.constant, (m, c, g))).order == 3
    with pytest.raises(ValueError, match="as many rows as gravity_torques"):
        axode.EquationOfMotion(m, c, g[1:])


@pytest.mark.parametrize("order", [0, 2])
def test_task_dynamics(order):
    equation, jacobian = make_equation(order), make_matrix(3, NV, order + 1)
    task_dynamics = axode.TaskDynamics(3, NV, order=order)
    assert (task_dynamics.rows, task_dynamics.nv, task_dynamics.order) == (3, NV, order)
    task_dynamics.update(equation, jacobian)

    j, j_rate = overdot.truncate(jacobian, order), overdot.dt(jacobian)
    m, c, g = equation.mass_matrix, equation.coriolis_matrix, equation.gravity_torques
    if order == 0:
        j, j_rate = overdot.value(j), overdot.value(j_rate)
    identity = np.eye(NV) if order == 0 else overdot.constant(np.eye(NV))
    inertia = np.linalg.inv(j @ np.linalg.inv(m) @ j.T)
    inverse = np.linalg.inv(m) @ j.T @ inertia
    remainder = inverse.T @ c - inertia @ j_rate
    expected = {
        "inertia": inertia,
        "coriolis_matrix": remainder @ inverse,
        "coupling_matrix": remainder @ (identity - inverse @ j),
        "gravity_force": inverse.T @ g,
        "jacobian_inverse": inverse,
    }
    for name, value in expected.items():
        result = getattr(task_dynamics, name)
        if order == 0:
            np.testing.assert_allclose(result, value, atol=1e-12, err_msg=name)
        else:
            assert result.order == order
            last = overdot.derivative(value, order)
            scale = np.max(np.abs(last))
            np.testing.assert_allclose(
                overdot.derivative(result, order), last, atol=1e-10 * scale, err_msg=name
            )


def test_task_dynamics_of_all_joints():
    equation = make_equation()
    task_dynamics = axode.TaskDynamics(NV, NV)
    task_dynamics.update(equation)
    np.testing.assert_array_equal(task_dynamics.inertia, equation.mass_matrix)
    np.testing.assert_array_equal(task_dynamics.coriolis_matrix, equation.coriolis_matrix)
    np.testing.assert_array_equal(task_dynamics.gravity_force, equation.gravity_torques)
    np.testing.assert_array_equal(task_dynamics.jacobian_inverse, np.eye(NV))
    with pytest.raises(ValueError, match="one row per velocity"):
        axode.TaskDynamics(3, NV).update(equation)


def test_singular_task():
    equation, jacobian = make_equation(), make_matrix(3, NV, 1)
    task_dynamics = axode.TaskDynamics(3, NV)
    task_dynamics.update(equation, jacobian)
    before = task_dynamics.inertia
    singular = np.concatenate([jacobian[:2], jacobian[:1]])
    with pytest.raises(axode.SingularityError, match="not independent"):
        task_dynamics.update(equation, singular)
    np.testing.assert_array_equal(task_dynamics.inertia, before)
    assert issubclass(axode.SingularityError, RuntimeError)


def exact_distance(jacobian, *sizes):
    """The definition in the documentation, for groups of rows with the given sizes."""
    groups = np.split(overdot.value(jacobian), np.cumsum(sizes)[:-1])
    scaled = [group / np.sqrt(np.mean(np.sum(group**2, axis=1))) for group in groups]
    return np.linalg.svd(np.concatenate(scaled), compute_uv=False)[-1]


def test_distance_to_a_singularity():
    equation, jacobian = make_equation(), make_matrix(3, NV, 1)
    task_dynamics = axode.TaskDynamics(3, NV)
    assert task_dynamics.distance_to_singularity == 0
    task_dynamics.update(equation, jacobian)
    distance = task_dynamics.distance_to_singularity
    exact = exact_distance(jacobian, 3)
    assert 0.999 * exact < distance < 1.2 * exact

    close = axode.TaskDynamics(3, NV, min_distance_to_singularity=0.99 * distance)
    close.update(equation, jacobian)
    far = axode.TaskDynamics(3, NV, min_distance_to_singularity=1.01 * distance)
    with pytest.raises(axode.SingularityError, match="not independent enough"):
        far.update(equation, jacobian)
    assert far.distance_to_singularity == distance
    np.testing.assert_array_equal(far.inertia, np.zeros((3, 3)))
    with pytest.raises(ValueError, match="the smallest distance to a singularity"):
        axode.TaskDynamics(3, NV, min_distance_to_singularity=1)
    with pytest.raises(TypeError):  # nobody would know what the number means
        axode.TaskDynamics(3, NV, 0.02)
    with pytest.raises(ValueError, match="more rows than the system has velocities"):
        axode.TaskDynamics(NV + 1, NV)


def test_task_with_several_units():
    equation, jacobian = make_equation(), make_matrix(6, NV, 1)
    task_dynamics = axode.TaskDynamics(6, NV)

    def distance(*sizes):
        task = axode.TrackingTask(6, NV, order=1)
        for rows in np.split(np.arange(6), np.cumsum(sizes)[:-1]):
            zeros = overdot.constant(np.zeros(len(rows)))
            task.append(zeros, jacobian[rows], zeros)
        task_dynamics.update(equation, task)
        return task_dynamics.distance_to_singularity

    for sizes in ((3, 3), (1, 5), (2, 2, 2)):
        exact = exact_distance(jacobian, *sizes)
        assert 0.999 * exact < distance(*sizes) < 1.2 * exact
    # Six rows are those of a frame
    task_dynamics.update(equation, jacobian)
    assert task_dynamics.distance_to_singularity == distance(6) == distance(3, 3)


def test_arm_that_is_stretched_out_along_an_axis():
    equation = axode.EquationOfMotion(np.eye(2), np.zeros((2, 2)), np.zeros(2))
    task_dynamics = axode.TaskDynamics(2, 2)
    # The entries of the first row are sines of zero and of pi, that is, zeros and rounding errors
    for angle in (0, np.pi):
        jacobian = [[-2 * np.sin(angle), -np.sin(angle)], [2 * np.cos(angle), np.cos(angle)]]
        with pytest.raises(axode.SingularityError):
            task_dynamics.update(equation, overdot.constant(jacobian))
        assert task_dynamics.distance_to_singularity < 1e-15


def test_mistakes_with_task_dynamics():
    equation, jacobian = make_equation(), make_matrix(3, NV, 1)
    task_dynamics = axode.TaskDynamics(3, NV)
    with pytest.raises(TypeError, match="jacobian is a plain array"):
        task_dynamics.update(equation, overdot.value(jacobian))
    with pytest.raises(ValueError, match="order of jacobian has to be at least 1, but it is 0"):
        task_dynamics.update(equation, overdot.truncate(jacobian, 0))
    with pytest.raises(ValueError, match="order of equation has to be at least 1, but it is 0"):
        axode.TaskDynamics(3, NV, order=1).update(equation, jacobian)
    with pytest.raises(ValueError, match="jacobian has size 2 x 7 instead of 3 x 7"):
        task_dynamics.update(equation, jacobian[:2])
    with pytest.raises(ValueError, match="jacobian has size 0 x 7 instead of 3 x 7"):
        task_dynamics.update(equation, axode.TrackingTask(3, NV, order=1))
    with pytest.raises(ValueError, match="order of task has to be at least 1, but it is 0"):
        task_dynamics.update(equation, axode.TrackingTask(3, NV, order=0))
    with pytest.raises(ValueError, match="between 0 and 3, but it is 4"):
        axode.TaskDynamics(3, NV, order=4)
    with pytest.raises(TypeError):
        axode.TaskDynamics(-1, NV)


@pytest.mark.parametrize("order", [0, 2])
def test_velocity_change(order):
    equation, transformation = make_equation(order), make_matrix(NV, 4, order + 1)
    change = axode.VelocityChange(4, NV, order=order)
    change.update(equation, transformation)
    result = change.equation_of_motion
    assert change.order == result.order == order

    t, t_rate = overdot.truncate(transformation, order), overdot.dt(transformation)
    if order == 0:
        t, t_rate = overdot.value(t), overdot.value(t_rate)
    m, c, g = equation.mass_matrix, equation.coriolis_matrix, equation.gravity_torques
    last = overdot.value if order == 0 else (lambda x: overdot.derivative(x, order))
    np.testing.assert_allclose(last(result.mass_matrix), last(t.T @ m @ t))
    np.testing.assert_allclose(last(result.coriolis_matrix), last(t.T @ (c @ t + m @ t_rate)))
    np.testing.assert_allclose(last(result.gravity_torques), last(t.T @ g))
    with pytest.raises(ValueError, match="order of transformation has to be at least"):
        change.update(equation, overdot.truncate(transformation, order))


def test_decoupled_equation_of_motion():
    model = make_floating_robot()
    q, v, a = model.random_configuration(RNG), *RNG.normal(size=(2, model.nv))
    kinematics = axode.Kinematics(model, order=2)
    kinematics.update(q, v, a)
    dynamics = axode.DynamicMatrices(model, order=1)
    dynamics.update(kinematics)
    equation = dynamics.equation_of_motion
    decoupled = axode.DecoupledEquationOfMotion(model.nv, order=1)
    decoupled.update(equation)
    result = decoupled.equation_of_motion
    assert (decoupled.order, result.order, decoupled.connection.order) == (1, 1, 2)

    m = overdot.value(equation.mass_matrix)
    connection = np.linalg.solve(m[:6, :6], m[:6, 6:])
    np.testing.assert_allclose(overdot.value(decoupled.connection), connection, atol=1e-12)
    np.testing.assert_allclose(overdot.value(result.mass_matrix)[:6, 6:], 0, atol=1e-12)
    np.testing.assert_allclose(overdot.value(result.mass_matrix)[:6, :6], m[:6, :6])

    velocity = overdot.value(decoupled.decouple_velocity(overdot.with_derivatives(v, a)))
    np.testing.assert_allclose(velocity, [*(v[:6] + connection @ v[6:]), *v[6:]])
    jacobian = make_matrix(3, model.nv, 2)
    new_jacobian = decoupled.decouple_jacobian(jacobian)
    assert new_jacobian.order == 2
    np.testing.assert_allclose(overdot.value(new_jacobian) @ velocity, overdot.value(jacobian) @ v)

    simple = axode.DecoupledEquationOfMotion(model.nv, size=3)
    simple.update(equation)
    assert simple.connection.shape == (3, model.nv - 3)


def test_constrained_motion():
    equation, jacobian = make_equation(), make_matrix(3, NV, 1)
    v, torques = RNG.normal(size=(2, NV))
    m, c, g = equation.mass_matrix, equation.coriolis_matrix, equation.gravity_torques
    j, j_rate = overdot.value(jacobian), overdot.derivative(jacobian, 1)

    motion = axode.ConstrainedMotion(3, NV)
    for rate in (None, np.array([1.0, 2.0, 3.0])):
        motion.update(equation, v, torques, jacobian, rate)
        acceleration, force = motion.acceleration, motion.constraint_force
        np.testing.assert_allclose(m @ acceleration + c @ v + g, torques + j.T @ force, atol=1e-11)
        expected = np.zeros(3) if rate is None else rate
        np.testing.assert_allclose(j @ acceleration + j_rate @ v, expected, atol=1e-11)

    # Every constraint twice
    motion = axode.ConstrainedMotion(6, NV, relative_tolerance=1e-9)
    motion.update(equation, v, torques, np.concatenate([jacobian, jacobian]))
    np.testing.assert_allclose(j @ motion.acceleration + j_rate @ v, 0, atol=1e-11)

    free = axode.ConstrainedMotion(0, NV)
    free.update(equation, v, torques)
    np.testing.assert_allclose(free.acceleration, np.linalg.solve(m, torques - c @ v - g))
    with pytest.raises(ValueError, match="constraints are missing"):
        motion.update(equation, v, torques)
    with pytest.raises(TypeError, match="needs a Jacobian"):
        free.update(equation, v, torques, rate=np.zeros(0))


def test_derivatives_of_poses():
    def pose(t):
        return axode.exp(overdot.array([t, np.sin(t), 0.2, t * t, 0.1, np.cos(t)]))

    check_derivatives(lambda t: axode.velocity(pose(overdot.time(overdot.value(t), 3))), order=2)
    check_derivatives(lambda t: axode.body_twist(pose(overdot.time(overdot.value(t), 3))), order=2)

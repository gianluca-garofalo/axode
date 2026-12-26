"""Tests of the kinematics and of the matrices of the equation of motion."""

import numpy as np
import pytest

import axode
import overdot
from derivatives import check_derivatives
from robots import make_arm, make_floating_robot, make_kinematics, make_motion

RNG = np.random.default_rng(4)
FACTORIZATIONS = axode.CoriolisFactorization


@pytest.fixture(params=[make_arm, make_floating_robot])
def model(request):
    return request.param()


@pytest.fixture
def state(model):
    """A configuration, a velocity and an acceleration."""
    q = model.random_configuration(RNG)
    return q, *RNG.normal(size=(2, model.nv))


# --- Kinematics ----------------------------------------------------------------------------------


def test_pose_of(model, state):
    q, _, _ = state
    kinematics = make_kinematics(model, q)
    for body in model.bodies[1:]:
        part = q[body.q_index : body.q_index + body.joint.nq]
        pose = kinematics.pose_of(body.parent) @ body.placement @ body.joint.transform(part)
        np.testing.assert_allclose(kinematics.pose_of(body.id), pose, atol=1e-13)
    hand = model.find_frame("hand")
    pose = kinematics.pose_of("hand")
    np.testing.assert_array_equal(pose, kinematics.pose_of(hand))
    np.testing.assert_allclose(pose, kinematics.pose_of(hand.body) @ hand.offset, atol=1e-14)
    first = model.bodies[1].id
    np.testing.assert_allclose(
        kinematics.pose_of("hand", reference=first),
        np.linalg.inv(kinematics.pose_of(first)) @ pose,
        atol=1e-13,
    )


def test_state(model, state):
    q, v, a = state
    kinematics = axode.Kinematics(model, order=2)
    assert (kinematics.order, kinematics.model) == (2, model)
    np.testing.assert_array_equal(kinematics.configuration, model.neutral_configuration())
    kinematics.update(q, v, a)
    np.testing.assert_allclose(kinematics.configuration, q, rtol=1e-15)
    assert kinematics.velocity.order == 1
    np.testing.assert_array_equal(overdot.derivative(kinematics.velocity, 1), a)
    np.testing.assert_array_equal(make_kinematics(model, q, v).velocity, v)
    with pytest.raises(ValueError, match="do not know the velocity"):
        _ = make_kinematics(model, q).velocity


def test_ways_to_describe_the_motion(state, model):
    q, v, a = state
    expected = make_kinematics(model, q, v, a).pose_of("hand")

    kinematics = axode.Kinematics(model, order=2)
    kinematics.update(q, overdot.with_derivatives(v, a))
    np.testing.assert_array_equal(
        overdot.derivative(kinematics.pose_of("hand"), 2), overdot.derivative(expected, 2)
    )
    kinematics.update(q, v=overdot.constant(v))
    np.testing.assert_allclose(
        overdot.derivative(kinematics.pose_of("hand"), 1), overdot.derivative(expected, 1)
    )
    kinematics.update(overdot.constant(q))
    np.testing.assert_array_equal(overdot.derivative(kinematics.pose_of("hand"), 1), 0)


def test_derivatives_of_pose(model):
    motion = make_motion(model)

    def pose(t):
        kinematics = axode.Kinematics(model, order=t.order)
        kinematics.update(motion(t))
        return kinematics.pose_of("hand")

    check_derivatives(pose, order=4, tolerance=1e-6)


def test_unclear_motions(model, state):
    q, v, a = state
    kinematics = [axode.Kinematics(model, order=k) for k in range(4)]
    with pytest.raises(TypeError, match=r"use update\(q, v\)"):
        kinematics[1].update(q)
    with pytest.raises(TypeError, match=r"use update\(q, v, a\)"):
        kinematics[2].update(q, v)
    with pytest.raises(TypeError, match="velocity is not needed"):
        kinematics[0].update(q, v)
    with pytest.raises(TypeError, match="acceleration is not needed"):
        kinematics[1].update(q, v, a)
    with pytest.raises(TypeError, match=r"overdot\.with_derivatives\(v, a, \.\.\.\)"):
        kinematics[3].update(q, v, a)
    with pytest.raises(TypeError, match="has to be a plain array"):
        kinematics[1].update(overdot.constant(q), v)
    with pytest.raises(TypeError, match="needs plain arrays"):
        kinematics[2].update(q, overdot.constant(v), a)
    with pytest.raises(TypeError, match="not the velocity"):
        kinematics[2].update(q, a=a)
    with pytest.raises(ValueError, match="order of q has to be at least 2, but it is 1"):
        kinematics[2].update(overdot.with_derivatives(q, q))
    with pytest.raises(ValueError, match="order of v has to be at least 2, but it is 1"):
        kinematics[3].update(q, overdot.with_derivatives(v, a))


def test_mistakes(model, state):
    q, v, _ = state
    with pytest.raises(ValueError, match="between 0 and 4, but it is 5"):
        axode.Kinematics(model, order=5)
    with pytest.raises(TypeError):
        axode.Kinematics(model)
    kinematics = axode.Kinematics(model, order=1)
    with pytest.raises(ValueError, match="velocity"):
        kinematics.update(q, v[1:])
    with pytest.raises(ValueError, match="NaN"):
        kinematics.update(np.nan * q, v)
    with pytest.raises(ValueError, match="nothing"):
        kinematics.pose_of("nothing")
    with pytest.raises(ValueError, match="another model|other model"):
        kinematics.pose_of(make_arm().find_frame("hand"))


# --- Frames --------------------------------------------------------------------------------------


@pytest.mark.parametrize("reference", ["world", "link2"])
def test_frame_motion(reference):
    model = make_arm()
    q, v = RNG.normal(size=(2, 7))
    kinematics = make_kinematics(model, q, v)
    hand = axode.FrameMotion(model, "hand", reference, order=1)
    assert isinstance(hand, axode.MovingFrame)
    assert (hand.order, hand.model) == (1, model)
    assert (hand.frame.name, hand.reference.name) == ("hand", reference)
    hand.update(kinematics)
    pose = kinematics.pose_of("hand", reference)
    np.testing.assert_allclose(overdot.value(hand.pose), overdot.value(pose), atol=1e-14)
    velocity = overdot.value(axode.velocity(pose))
    np.testing.assert_allclose(overdot.value(hand.jacobian) @ v, velocity, atol=1e-13)


def test_derivatives_of_frame_motion(model):
    motion = make_motion(model)

    def jacobian(t):
        kinematics = axode.Kinematics(model, order=t.order)
        kinematics.update(motion(t))
        hand = axode.FrameMotion(model, model.find_frame("hand"), order=t.order)
        hand.update(kinematics)
        return hand.jacobian

    check_derivatives(jacobian, tolerance=1e-6)


def test_results_do_not_change_later():
    model = make_arm()
    kinematics = axode.Kinematics(model, order=1)
    hand = axode.FrameMotion(model, "hand", order=0)
    dynamics = axode.DynamicMatrices(model)
    before = hand.pose, hand.jacobian, dynamics.equation_of_motion
    copies = hand.pose.copy(), hand.jacobian.copy(), before[2].mass_matrix
    kinematics.update(np.ones(7), np.ones(7))
    hand.update(kinematics)
    dynamics.update(kinematics)
    np.testing.assert_array_equal(before[0], copies[0])
    np.testing.assert_array_equal(before[1], copies[1])
    np.testing.assert_array_equal(before[2].mass_matrix, copies[2])
    assert not np.array_equal(dynamics.equation_of_motion.mass_matrix, copies[2])


def test_objects_do_not_share_the_arrays_of_the_user():
    # Elsewhere, an array became read-only because an object kept it instead of a copy:
    # https://github.com/kevinzakka/mink/pull/199
    q, pose, jacobian, mass_matrix = np.full(7, 0.5), np.eye(4), np.ones((6, 7)), np.eye(7)
    kinematics = axode.Kinematics(make_arm(), order=0)
    kinematics.update(q)
    frame = axode.MovingFrame(pose, jacobian)
    equation = axode.EquationOfMotion(mass_matrix, mass_matrix, q)
    for array in (q, pose, jacobian, mass_matrix):
        array[...] = 0
    np.testing.assert_array_equal(kinematics.configuration, np.full(7, 0.5))
    np.testing.assert_array_equal(frame.pose, np.eye(4))
    np.testing.assert_array_equal(frame.jacobian, np.ones((6, 7)))
    np.testing.assert_array_equal(equation.mass_matrix, np.eye(7))
    np.testing.assert_array_equal(equation.gravity_torques, np.full(7, 0.5))


def test_wrong_orders():
    model = make_arm()
    kinematics = axode.Kinematics(model, order=1)
    with pytest.raises(ValueError, match="order of kinematics has to be at least 2, but it is 1"):
        axode.FrameMotion(model, "hand", order=2).update(kinematics)
    with pytest.raises(ValueError, match="order of kinematics has to be at least 2, but it is 1"):
        axode.DynamicMatrices(model, order=1).update(kinematics)
    with pytest.raises(ValueError, match="order of kinematics has to be at least 2, but it is 1"):
        axode.CentroidalDynamics(model, order=2).update(kinematics)
    with pytest.raises(ValueError, match="model"):
        axode.FrameMotion(make_arm(), "hand", order=1).update(kinematics)
    # The second argument is not the order, so a number must not be taken for something else
    with pytest.raises(TypeError, match="incompatible function arguments"):
        axode.DynamicMatrices(model, 1)


# --- Dynamics ------------------------------------------------------------------------------------


def body_twists(model, q, v):
    """The twist of every body along its own axes."""
    kinematics = make_kinematics(model, q, v)
    return [
        (body.inertia, overdot.value(axode.body_twist(kinematics.pose_of(body.id))))
        for body in model.bodies[1:]
    ]


def potential_energy(model, q):
    kinematics = make_kinematics(model, q)
    points = [
        (
            body.inertia.mass,
            axode.map_point(kinematics.pose_of(body.id), body.inertia.center_of_mass()),
        )
        for body in model.bodies[1:]
    ]
    return -sum(mass * model.gravity @ point for mass, point in points)


def test_mass_matrix(model, state):
    q, v, _ = state
    dynamics = axode.DynamicMatrices(model)
    dynamics.update(make_kinematics(model, q, v))
    mass_matrix = dynamics.equation_of_motion.mass_matrix
    np.testing.assert_array_equal(mass_matrix, mass_matrix.T)
    kinetic_energy = (
        sum(twist @ (inertia @ twist) for inertia, twist in body_twists(model, q, v)) / 2
    )
    assert v @ mass_matrix @ v / 2 == pytest.approx(kinetic_energy)


def test_gravity_torques(model, state):
    q, v, _ = state
    dynamics = axode.DynamicMatrices(model)
    dynamics.update(make_kinematics(model, q, v))
    step = 1e-5
    torques = [
        potential_energy(model, model.integrate(q, e, step))
        - potential_energy(model, model.integrate(q, e, -step))
        for e in np.eye(model.nv)
    ]
    gravity_torques = dynamics.equation_of_motion.gravity_torques
    np.testing.assert_allclose(gravity_torques, np.divide(torques, 2 * step), atol=1e-7)


@pytest.mark.parametrize(
    "factorization",
    [
        FACTORIZATIONS.CHRISTOFFEL,
        FACTORIZATIONS.ADJOINT,
        FACTORIZATIONS.MOMENTUM,
        FACTORIZATIONS.ROTATIONAL,
    ],
)
def test_coriolis_matrix(factorization):
    model = make_arm()
    q, v, a = RNG.normal(size=(3, 7))
    dynamics = axode.DynamicMatrices(model, factorization, order=1)
    dynamics.update(make_kinematics(model, q, v, a))
    equation = dynamics.equation_of_motion
    assert (dynamics.order, equation.order, dynamics.model) == (1, 1, model)
    c = overdot.value(equation.coriolis_matrix)
    np.testing.assert_allclose(overdot.derivative(equation.mass_matrix, 1), c + c.T, atol=1e-13)

    # The equation of Lagrange: C v = dM v - d(v.T M v / 2)/dq
    step = 1e-5
    energies = []
    for e in np.eye(7):
        mass_matrices = []
        for sign in (1, -1):
            dynamics.update(make_kinematics(model, q + sign * step * e, v, a))
            mass_matrices.append(overdot.value(dynamics.equation_of_motion.mass_matrix))
        energies.append(v @ (mass_matrices[0] - mass_matrices[1]) @ v / 2 / (2 * step))
    np.testing.assert_allclose(c @ v, (c + c.T) @ v - energies, atol=1e-7)


def test_derivatives_of_dynamic_matrices(model):
    motion = make_motion(model)

    def evaluate(name):
        def matrix(t):
            kinematics = axode.Kinematics(model, order=t.order + 1)
            kinematics.update(motion(overdot.time(overdot.value(t), t.order + 1)))
            dynamics = axode.DynamicMatrices(model, order=t.order)
            dynamics.update(kinematics)
            return getattr(dynamics.equation_of_motion, name)

        return matrix

    for name in ("mass_matrix", "coriolis_matrix", "gravity_torques"):
        check_derivatives(evaluate(name), tolerance=1e-6)


def test_centroidal_dynamics(model, state):
    q, v, _ = state
    kinematics = make_kinematics(model, q, v)
    centroidal = axode.CentroidalDynamics(model, order=1)
    centroidal.update(kinematics)
    assert (centroidal.order, centroidal.model) == (1, model)
    mass = model.total_mass()
    assert centroidal.mass == pytest.approx(mass)

    energy = centroidal.potential_energy()
    center = overdot.value(centroidal.center_of_mass())
    assert overdot.value(energy) == pytest.approx(potential_energy(model, q))
    assert overdot.value(energy) == pytest.approx(-mass * model.gravity @ center)

    velocity = overdot.derivative(centroidal.center_of_mass(), 1)
    jacobian = overdot.value(centroidal.center_of_mass_jacobian())
    np.testing.assert_allclose(jacobian @ v, velocity, atol=1e-13)

    momentum = np.zeros(6)  # with respect to the world
    for body in model.bodies[1:]:
        pose = kinematics.pose_of(body.id)
        body_momentum = body.inertia @ overdot.value(axode.body_twist(pose))
        momentum += axode.map_wrench(overdot.value(pose), body_momentum)
    np.testing.assert_allclose(
        overdot.value(centroidal.spatial_momentum_matrix()) @ v, momentum, atol=1e-12
    )
    momentum[3:] -= np.cross(center, momentum[:3])
    np.testing.assert_allclose(
        overdot.value(centroidal.centroidal_momentum_matrix()) @ v, momentum, atol=1e-12
    )

    dynamics = axode.DynamicMatrices(model)
    dynamics.update(kinematics)
    assert dynamics.centroidal.order == 1
    np.testing.assert_allclose(overdot.value(dynamics.centroidal.center_of_mass()), center)


def test_plain_results():
    model = make_arm()
    centroidal = axode.CentroidalDynamics(model, order=0)
    assert isinstance(centroidal.potential_energy(), float)
    assert isinstance(centroidal.center_of_mass(), np.ndarray)
    assert isinstance(centroidal.center_of_mass_jacobian(), np.ndarray)
    with pytest.raises(ValueError, match="read-only"):
        axode.DynamicMatrices(model).equation_of_motion.mass_matrix[0, 0] = 1

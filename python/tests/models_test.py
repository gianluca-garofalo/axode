"""Tests of joints, inertias and models of robots."""

import ctypes

import numpy as np
import pytest

import axode
import overdot
from robots import X, Y, Z, make_arm, make_floating_robot, make_link_inertia

RNG = np.random.default_rng(2)
Joint = axode.Joint
INERTIA = axode.Inertia.from_center_of_mass(2.0, [0.1, 0.2, 0.3], np.diag([0.2, 0.3, 0.4]))


# --- Joints --------------------------------------------------------------------------------------


def turn(axis, angle, point=(0, 0, 0)):
    """The pose after a rotation about an axis through a point."""
    rotation = axode.exp(angle * np.asarray(axis))
    return axode.make_pose(point - rotation @ point, rotation)


@pytest.mark.parametrize(
    ("joint", "transform"),
    [
        (Joint.revolute([0, 0, 2]), lambda q: turn(Z, q[0])),
        (Joint.revolute(X, point=[1, 2, 3]), lambda q: turn(X, q[0], [1, 2, 3])),
        (Joint.prismatic(Y), lambda q: axode.make_pose(q[0] * Y)),
        (Joint.helical(X, 0.1), lambda q: axode.make_pose(0.1 * q[0] * X) @ turn(X, q[0])),
        (Joint.helical(X, 0.0, Y), lambda q: turn(X, q[0], Y)),
        (Joint.universal(X, Y), lambda q: turn(X, q[0]) @ turn(Y, q[1])),
        (Joint.universal(X, Y, Z), lambda q: turn(X, q[0], Z) @ turn(Y, q[1], Z)),
        (Joint.planar(Z), lambda q: axode.make_pose([q[0], q[1], 0]) @ turn(Z, q[2])),
        (
            Joint.screws(np.eye(6)[:, [1, 3]]),
            lambda q: axode.make_pose(q[0] * Y) @ turn(X, q[1]),
        ),
    ],
)
def test_joints_with_screws(joint, transform):
    assert joint.type == Joint.Type.SCREWS
    assert joint.nq == joint.nv == joint.twists().shape[1]
    q = RNG.normal(size=joint.nq)
    np.testing.assert_allclose(joint.transform(q), transform(q), atol=1e-14)
    np.testing.assert_array_equal(joint.neutral_configuration(), np.zeros(joint.nq))
    np.testing.assert_allclose(joint.integrate(q, q), 2 * q)
    np.testing.assert_allclose(joint.difference(q, 3 * q), 2 * q)
    np.testing.assert_array_equal(joint.normalize(q), q)


def test_fixed_joint():
    for joint in (Joint(), Joint.fixed()):
        assert (joint.type, joint.nq, joint.nv) == (Joint.Type.FIXED, 0, 0)
        np.testing.assert_array_equal(joint.transform([]), np.eye(4))


@pytest.mark.parametrize("joint", [Joint.free(), Joint.spherical(), Joint.spherical([1, 2, 3])])
def test_joints_with_quaternions(joint):
    assert joint.nq == joint.nv + 1
    q = joint.integrate(joint.neutral_configuration(), RNG.normal(size=joint.nv))
    v = RNG.normal(size=joint.nv)
    # The child moves with a constant twist along its own axes
    moved = joint.transform(q) @ axode.exp(joint.twists() @ v)
    np.testing.assert_allclose(joint.transform(joint.integrate(q, v)), moved, atol=1e-13)
    np.testing.assert_allclose(joint.difference(q, joint.integrate(q, v)), v, atol=1e-13)
    again = joint.configuration_from_pose(joint.transform(q))
    again[-4:] *= np.sign(again[-4:] @ q[-4:])  # both signs mean the same rotation
    np.testing.assert_allclose(again, q, atol=1e-14)
    np.testing.assert_allclose(joint.normalize([*q[:-4], *(2 * q[-4:])]), q, atol=1e-14)


def test_mistakes_with_joints():
    with pytest.raises(ValueError, match="axis must not be zero"):
        Joint.revolute([0, 0, 0])
    with pytest.raises(ValueError, match="quaternion"):
        Joint.spherical().normalize([0, 0, 0, 0])
    with pytest.raises(ValueError, match="^Joint.configuration_from_pose: "):
        Joint.revolute(X).configuration_from_pose(np.eye(4))
    with pytest.raises(ValueError, match="no rigid transformation"):
        Joint.free().configuration_from_pose(np.diag([2, 1, 1, 1]))


# --- Inertias ------------------------------------------------------------------------------------


def test_inertia():
    mass, center = 2.0, np.array([0.1, 0.2, 0.3])
    about_center = np.diag([0.2, 0.3, 0.4])
    about_origin = about_center - mass * axode.skew(center) @ axode.skew(center)
    assert INERTIA.mass == mass
    np.testing.assert_allclose(INERTIA.first_moment, mass * center)
    np.testing.assert_allclose(INERTIA.rotational_inertia, about_origin)
    np.testing.assert_allclose(INERTIA.center_of_mass(), center)
    np.testing.assert_allclose(INERTIA.inertia_about_center_of_mass(), about_center, atol=1e-15)

    h = axode.skew(mass * center)
    matrix = np.block([[mass * np.eye(3), -h], [h, about_origin]])
    np.testing.assert_allclose(INERTIA.matrix(), matrix)
    twist = RNG.normal(size=6)
    np.testing.assert_allclose(INERTIA @ twist, matrix @ twist)

    i = about_origin
    parameters = [mass, *(mass * center), i[0, 0], i[1, 1], i[2, 2], i[0, 1], i[0, 2], i[1, 2]]
    np.testing.assert_allclose(INERTIA.parameters(), parameters)
    pseudo_inertia = np.block(
        [
            [np.trace(i) / 2 * np.eye(3) - i, (mass * center)[:, None]],
            [(mass * center)[None], mass * np.eye(1)],
        ]
    )
    np.testing.assert_allclose(INERTIA.pseudo_inertia(), pseudo_inertia)
    assert INERTIA.is_physically_consistent()
    assert not axode.Inertia().is_physically_consistent()
    for copy in (
        axode.Inertia.from_origin(mass, center, about_origin),
        axode.Inertia.from_matrix(matrix),
        axode.Inertia.from_parameters(parameters),
        axode.Inertia.from_pseudo_inertia(pseudo_inertia),
    ):
        np.testing.assert_allclose(copy.matrix(), matrix, atol=1e-15)
    with pytest.raises(ValueError, match="use from_center_of_mass"):
        axode.Inertia.from_origin(3, [0, 0, 0.2], np.diag([0.02, 0.02, 0.01]))


def test_operations_with_inertias():
    np.testing.assert_allclose((INERTIA + INERTIA).matrix(), 2 * INERTIA.matrix())
    np.testing.assert_allclose(
        sum([INERTIA, INERTIA], axode.Inertia()).matrix(), 2 * INERTIA.matrix()
    )
    pose = axode.exp(RNG.normal(size=6))
    to_b = axode.adjoint(axode.inverse(pose))
    np.testing.assert_allclose(
        axode.map_inertia(pose, INERTIA).matrix(), to_b.T @ INERTIA.matrix() @ to_b, atol=1e-13
    )


def test_mistakes_with_inertias():
    with pytest.raises(ValueError, match="without mass"):
        axode.Inertia().center_of_mass()
    with pytest.raises(ValueError):
        axode.Inertia.from_matrix(np.ones((6, 6)))
    with pytest.raises(ValueError, match="read-only"):
        INERTIA.first_moment[0] = 1


# --- Models --------------------------------------------------------------------------------------


def test_robot_model():
    model = make_floating_robot()
    assert (model.name, model.nq, model.nv, model.num_bodies) == ("floating robot", 13, 11, 4)
    assert [body.name for body in model.bodies] == ["world", "base", "shoulder", "elbow", "slider"]
    assert [body.id.number for body in model.bodies] == [0, 1, 2, 3, 4]
    assert model.bodies[0].id == axode.BodyId.WORLD
    elbow = model.find_body("elbow")
    assert (elbow.q_index, elbow.v_index, elbow.subtree_size) == (11, 9, 1)
    assert (elbow.joint_name, elbow.mimic) == ("elbow_joint", None)
    assert elbow.joint.type == Joint.Type.SCREWS
    assert elbow.inertia.mass == 1
    np.testing.assert_array_equal(elbow.placement, axode.make_pose([0, 0, 0.3]))
    assert model.find_joint("elbow_joint").id == elbow.id
    assert model.body(elbow.parent).name == "shoulder"
    assert model.is_ancestor(model.find_body("base").id, elbow.id)
    assert not model.is_ancestor(elbow.id, model.find_body("base").id)
    assert [model.body(leaf).name for leaf in model.leaves()] == ["elbow", "slider"]
    assert model.body_of_dof(9) == elbow.id
    assert model.total_mass() == 8
    np.testing.assert_array_equal(model.gravity, [0, 0, -9.81])
    parameters = model.inertial_parameters()
    assert parameters.shape == (10 * model.num_bodies,)
    for body in model.bodies[1:]:
        own = parameters[body.parameter_index :][:10]
        np.testing.assert_array_equal(own, body.inertia.parameters())


def test_frames():
    model = make_arm()
    assert [frame.name for frame in model.frames[:2]] == ["world", "link1"]
    hand = model.find_frame("hand")
    assert (hand.name, hand.body) == ("hand", model.find_body("link7").id)
    np.testing.assert_array_equal(hand.offset, axode.make_pose([0, 0, 0.2]))
    assert model.has_frame("hand")
    assert not model.has_frame("foot")
    frame = axode.Frame(hand.body, offset=hand.offset, name="copy")
    assert (frame.body, frame.name) == (hand.body, "copy")
    np.testing.assert_array_equal(axode.Frame(hand.body).offset, np.eye(4))
    with pytest.raises(ValueError, match=r"shape \(4, 4\), but the shape is \(3, 3\)"):
        axode.Frame(hand.body, np.eye(3))
    with pytest.raises(ValueError, match="no rigid transformation"):
        axode.Frame(hand.body, np.ones((4, 4)) * [[1], [1], [1], [0]] + np.diag([0, 0, 0, 1]))


def test_configurations():
    model = make_floating_robot()
    neutral = model.neutral_configuration()
    np.testing.assert_array_equal(neutral, [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    q = model.random_configuration(np.random.default_rng(3))
    np.testing.assert_array_equal(q, model.random_configuration(np.random.default_rng(3)))
    for no_generator in [3, np.random.RandomState(3)]:
        with pytest.raises(TypeError, match="needs a generator like"):
            model.random_configuration(no_generator)
    v = RNG.normal(size=model.nv)
    end = model.integrate(q, v, 0.5)
    np.testing.assert_allclose(model.difference(q, end), 0.5 * v, atol=1e-13)
    for body in model.bodies:
        part = slice(body.q_index, body.q_index + body.joint.nq)
        step = 0.5 * v[body.v_index : body.v_index + body.joint.nv]
        np.testing.assert_allclose(end[part], body.joint.integrate(q[part], step), atol=1e-14)
    np.testing.assert_allclose(model.normalize(q), q, atol=1e-15)
    with pytest.raises(ValueError, match="velocity"):
        model.integrate(q, q, 0.5)


def test_limits():
    builder = axode.RobotBuilder("slider")
    limits = axode.DofLimits(lower=-1, upper=2, velocity=3, effort=4)
    assert (limits.lower, limits.upper, limits.velocity, limits.effort) == (-1, 2, 3, 4)
    builder.add_link("a", joint=Joint.prismatic(X), limits=[limits])
    builder.add_link("b", joint=Joint.prismatic(X), limits=[axode.DofLimits(upper=5)])
    model = builder.build()
    np.testing.assert_array_equal(model.limits.lower, [-1, -np.inf])
    np.testing.assert_array_equal(model.limits.upper, [2, 5])
    np.testing.assert_array_equal(model.limits.velocity, [3, np.inf])
    np.testing.assert_array_equal(model.limits.effort, [4, np.inf])
    for _ in range(10):
        assert -1 <= model.random_configuration(RNG)[0] <= 2


def test_mimic_joints():
    builder = axode.RobotBuilder("gripper")
    builder.add_link("left", joint=Joint.prismatic(X), joint_name="finger")
    mimic = axode.Mimic("finger", multiplier=-1.0, offset=0.1)
    builder.add_link("right", joint=Joint.prismatic(X), mimic=mimic)
    model = builder.build()
    assert model.nq == 1
    right = model.find_body("right")
    assert right.q_index == 0
    assert (right.mimic.joint, right.mimic.multiplier, right.mimic.offset) == ("finger", -1, 0.1)
    pose = right.placement @ right.joint.transform([0.3])
    np.testing.assert_allclose(pose[:3, 3], [-0.3 + 0.1, 0, 0])


def test_joints_with_a_single_coordinate():
    limits = axode.DofLimits(lower=-1, upper=3, velocity=5, effort=8)
    mimic = axode.Mimic("left_joint", multiplier=-2.0, offset=0.5)
    builder = axode.RobotBuilder("gripper")
    builder.add_link("left", joint=Joint.prismatic(X), limits=[limits])
    builder.add_link("right", joint=Joint.prismatic(X), mimic=mimic)
    builder.add_link("camera", joint=Joint.free())
    model = builder.build()
    q = model.neutral_configuration()
    model.set_joint_position("left_joint", 0.3, q)
    np.testing.assert_array_equal(q[1:], model.neutral_configuration()[1:])
    assert model.joint_position("left_joint", q) == q[0] == 0.3
    assert model.joint_position("right_joint", q) == pytest.approx(-0.1)
    model.set_joint_position("right_joint", 0.7, q)
    assert q[0] == pytest.approx(-0.1)
    right = model.joint_limits("right_joint")
    assert (right.lower, right.upper, right.velocity, right.effort) == (-5.5, 2.5, 10, 4)

    motion = np.zeros((model.nq, 3))
    model.set_joint_position("left_joint", 0.3, motion[:, 1])
    model.set_joint_position("left_joint", 0.4, motion[::-1, 2])
    assert (motion[0, 1], motion[-1, 2]) == (0.3, 0.4)
    assert np.count_nonzero(motion) == 2
    read_only = q.copy()
    read_only.setflags(write=False)
    memory = (ctypes.c_double * len(q))(*q)
    for wrong in (
        list(q),
        q.astype(int),
        q.astype(np.float32),
        read_only,
        memory,
        overdot.constant(q),
    ):
        with pytest.raises(TypeError, match="set_joint_position changes q"):
            model.set_joint_position("left_joint", 0.3, wrong)
    with pytest.raises(ValueError, match="'camera_joint' has 7 coordinates instead of one"):
        model.joint_position("camera_joint", q)
    with pytest.raises(ValueError, match="set_joint_position: the configuration has size 2"):
        model.set_joint_position("left_joint", 0.3, q[:2])


def test_builder():
    builder = axode.RobotBuilder("pendulum", context="test: ")
    assert builder.add_link("rod", joint=Joint.revolute(X)) is builder
    assert builder.add_frame("tip", "rod", axode.make_pose([0, 0, -1])) is builder
    assert builder.set_gravity([1, 2, 3]) is builder
    np.testing.assert_array_equal(builder.build().gravity, [1, 2, 3])
    with pytest.raises(axode.ModelError, match="test: .*rod"):
        builder.add_link("rod")
    with pytest.raises(axode.ModelError, match="body"):
        builder.add_link("hand", parent="body").build()
    assert issubclass(axode.ModelError, RuntimeError)
    with pytest.raises(TypeError):  # the meaning of the arguments would not be clear
        builder.add_link("foot", "rod")


def test_mistakes_with_models():
    model, other = make_arm(), make_arm()
    with pytest.raises(ValueError, match="another model|other model"):
        model.body(other.find_body("link1").id)
    for find in (model.find_body, model.find_joint, model.find_frame):
        with pytest.raises(ValueError, match="nothing"):
            find("nothing")
    # Names of functions as in Python, but not in a text between quotation marks
    with pytest.raises(ValueError, match="use find_frame"):
        model.find_body("hand")
    with pytest.raises(ValueError, match="'FindBody'"):
        model.find_body("FindBody")


def test_equality_and_representations():
    model = make_arm()
    assert model == axode.Kinematics(model, order=0).model
    assert hash(model) == hash(axode.Kinematics(model, order=0).model)
    assert model != make_arm()
    body = model.find_body("link1")
    assert len({body.id, model.find_body("link1").id, model.find_body("link2").id}) == 2
    assert repr(model) == "<RobotModel 'arm' with 7 bodies, nq=7, nv=7>"
    assert repr(body) == "<Body 'link1'>"
    assert repr(body.id) == "<BodyId with number=1>"
    assert repr(body.joint) == "<Joint SCREWS with nq=1, nv=1>"
    assert repr(body.inertia) == "<Inertia with mass=2.0>"
    assert repr(model.find_frame("hand")) == "<Frame 'hand'>"


def test_parts_outlive_their_model():
    body = make_arm().bodies[3]
    frame = make_arm().find_frame("hand")
    limits = make_arm().limits
    assert (body.name, frame.name, len(limits.upper)) == ("link3", "hand", 7)


# --- Models from other models --------------------------------------------------------------------


def test_model_operations():
    model = make_arm()
    q = 0.1 * np.arange(7)
    hand = axode.Kinematics(model, order=0)
    hand.update(q)

    locked = axode.lock_joints(model, [model.find_body("link2").id], q)
    assert locked.nv == 6
    merged = axode.merge_fixed_joints(locked)
    assert merged.num_bodies == 6
    kinematics = axode.Kinematics(merged, order=0)
    kinematics.update(np.delete(q, 1))
    np.testing.assert_allclose(kinematics.pose_of("hand"), hand.pose_of("hand"), atol=1e-14)

    heavy = axode.with_inertial_parameters(model, 2 * model.inertial_parameters())
    assert heavy.total_mass() == 2 * model.total_mass()


def test_reroot_and_attach():
    model = make_arm(2)
    turned = axode.reroot(model, model.find_body("link2").id)
    assert turned.total_mass() == model.total_mass()
    assert turned.bodies[1].name == "link2"

    pair = axode.attach(model, "hand", make_arm(3), prefix="second_")
    assert pair.num_bodies == 5
    kinematics = axode.Kinematics(pair, order=0)
    placement = axode.make_pose([0, 0, 0.1])
    np.testing.assert_allclose(
        kinematics.pose_of("second_link1"), kinematics.pose_of("hand") @ placement
    )
    with pytest.raises(axode.ModelError, match="link1"):
        axode.attach(model, model.find_frame("hand"), make_arm(3))


def test_to_graphviz():
    text = axode.to_graphviz(make_arm(2))
    assert text.startswith("digraph")
    assert "link1" in text


def test_link_inertia():  # of the helper for the tests
    assert make_link_inertia(0.3).is_physically_consistent()

"""The Python code of docs/questions.md, which is between "begin" and "end"."""

import pathlib

import numpy as np
import pytest

import axode
import overdot

ROBOTS = pathlib.Path(__file__).parents[2] / "examples" / "robots"

ARM_FOR_XACRO = """<?xml version="1.0"?>
<robot name="arm" xmlns:xacro="http://www.ros.org/wiki/xacro">
  <xacro:property name="length" value="0.4"/>
  <xacro:macro name="rod" params="name parent height">
    <link name="${name}">
      <inertial>
        <origin xyz="0 0 ${length / 2}"/> <mass value="2"/>
        <inertia ixx="0.02" iyy="0.02" izz="0.002"/>
      </inertial>
    </link>
    <joint name="${name}_joint" type="revolute">
      <parent link="${parent}"/> <child link="${name}"/> <origin xyz="0 0 ${height}"/>
      <axis xyz="0 1 0"/> <limit lower="-2" upper="2" velocity="3" effort="50"/>
    </joint>
  </xacro:macro>
  <link name="base"/>
  <xacro:rod name="upper" parent="base" height="0.1"/>
  <xacro:rod name="lower" parent="upper" height="${length}"/>
</robot>
"""

ARM_FOR_MUJOCO = """
<mujoco>
  <option gravity="0 0 -9.81"/>
  <worldbody>
    <body name="cart" pos="0.1 0 0.2">
      <joint name="rail" type="slide" axis="0 1 0"/>
      <geom type="box" size="0.1 0.2 0.05" pos="0.02 0 0.01"/>
      <body name="arm" pos="0.05 0 0.1" euler="0 45 0">
        <joint name="shoulder" type="hinge" axis="1 0 1" pos="0 0.01 0.02"/>
        <geom type="capsule" fromto="0 0 0 0 0.05 0.4" size="0.03"/>
        <body name="plate" pos="0 0.05 0.4">
          <geom type="box" size="0.04 0.03 0.01"/>
          <body name="finger" pos="0 0 0.05">
            <joint name="finger" type="hinge" axis="0 1 0"/>
            <geom type="capsule" fromto="0 0 0 0.03 0 0.08" size="0.01"/>
          </body>
        </body>
      </body>
    </body>
  </worldbody>
</mujoco>
"""


def test_file_for_xacro(tmp_path, monkeypatch):
    pytest.importorskip("xacro")
    monkeypatch.chdir(tmp_path)
    pathlib.Path("robot.urdf.xacro").write_text(ARM_FOR_XACRO)
    # begin xacro
    import xacro

    model = axode.parse_urdf(xacro.process_file("robot.urdf.xacro").toxml())
    # end
    assert model.nv == 2
    assert model.total_mass() == 4
    np.testing.assert_allclose(model.find_body("lower").placement[:3, 3], [0, 0, 0.4])
    with pytest.raises(axode.ModelError, match="is an instruction for xacro"):
        axode.load_urdf("robot.urdf.xacro")


def test_model_of_mujoco():
    mujoco = pytest.importorskip("mujoco", exc_type=ImportError)

    # begin from_mujoco
    def from_mujoco(source):
        """The bodies of a model of MuJoCo, which can have one hinge or one slider each."""
        robot = axode.RobotBuilder("robot").set_gravity(source.opt.gravity)
        for i in range(1, source.nbody):
            body = source.body(i)
            turn = axode.rotation_from_quaternion(body.iquat)
            moments = turn @ np.diag(body.inertia) @ turn.T
            joint, name = axode.Joint.fixed(), f"{body.name} is fixed"
            if body.jntnum[0] > 0:
                source_joint = source.joint(body.jntadr[0])
                name = source_joint.name
                if source_joint.type[0] == mujoco.mjtJoint.mjJNT_HINGE:
                    joint = axode.Joint.revolute(source_joint.axis, source_joint.pos)
                else:
                    joint = axode.Joint.prismatic(source_joint.axis)
            robot.add_link(
                body.name,
                parent=source.body(body.parentid[0]).name,
                joint=joint,
                placement=axode.make_pose(body.pos, axode.rotation_from_quaternion(body.quat)),
                inertia=axode.Inertia.from_center_of_mass(body.mass[0], body.ipos, moments),
                joint_name=name,
            )
        return robot.build()

    # end
    source = mujoco.MjModel.from_xml_string(ARM_FOR_MUJOCO)
    data = mujoco.MjData(source)
    robot = from_mujoco(source)
    q, v, a = np.random.default_rng(1).normal(size=(3, robot.nv))
    data.qpos[:], data.qvel[:], data.qacc[:] = q, v, a
    mujoco.mj_inverse(source, data)
    dynamics = axode.InverseDynamics(robot)
    dynamics.update(q, v, a)
    np.testing.assert_allclose(dynamics.torques, data.qfrc_inverse, atol=1e-10)
    kinematics = axode.Kinematics(robot, order=0)
    kinematics.update(q)
    finger = kinematics.pose_of("finger")
    np.testing.assert_allclose(finger[:3, 3], data.body("finger").xpos, atol=1e-12)


def test_load_from_measured_torques():
    model = axode.load_urdf(ROBOTS / "arm.urdf")
    center, moments = [0.01, -0.02, 0.05], np.diag([0.004, 0.004, 0.002])
    load = axode.Inertia.from_center_of_mass(2.0, center, moments)
    box = axode.RobotBuilder("box").add_link("box", inertia=load).build()
    robot = axode.InverseDynamics(axode.attach(model, "hand", box))

    # A motion in which all joints accelerate, and torques with some noise
    rng = np.random.default_rng(16)
    amplitude = rng.uniform(0.2, 0.6, (model.nv, 5)) / np.arange(1, 6)
    phase = rng.uniform(0, 2 * np.pi, (model.nv, 5))
    frequency = 2 * np.pi * 0.2 * np.arange(1, 6)
    samples = []
    for t in np.linspace(0, 5, 200):
        angle = frequency * t + phase
        q = (amplitude * np.sin(angle)).sum(1)
        v = (amplitude * frequency * np.cos(angle)).sum(1)
        a = -(amplitude * frequency**2 * np.sin(angle)).sum(1)
        robot.update(q, v, a)
        samples.append((q, v, a, robot.torques + 0.05 * rng.normal(size=model.nv)))

    # begin identification
    kinematics = axode.Kinematics(model, order=1)
    regressor = axode.Regressor(model)
    without_load = axode.InverseDynamics(model)
    hand = model.find_frame("hand")
    first = model.body(hand.body).parameter_index
    matrices, vectors = [], []
    for q, v, a, torques in samples:
        kinematics.update(q, v)
        regressor.update_torque(kinematics, v, a)
        without_load.update(q, v, a)
        matrices.append(regressor.torque[:, first : first + 10])
        vectors.append(torques - without_load.torques)
    found = np.linalg.lstsq(np.vstack(matrices), np.concatenate(vectors), rcond=None)[0]
    inertia = axode.map_inertia(axode.inverse(hand.offset), axode.Inertia.from_parameters(found))
    print(inertia.mass, inertia.center_of_mass())
    # end
    np.testing.assert_allclose(inertia.mass, 2.0, atol=0.02)
    np.testing.assert_allclose(inertia.center_of_mass(), center, atol=1e-3)


# https://robotics.stackexchange.com/questions/14714
def test_calibration():
    model = axode.load_urdf(ROBOTS / "arm.urdf")
    rng = np.random.default_rng(0)
    builder = axode.RobotBuilder("the real arm")
    for body in model.bodies[1:]:
        twist = np.concatenate([rng.normal(size=3, scale=2e-3), rng.normal(size=3, scale=5e-3)])
        placement = body.placement @ axode.exp(twist)
        parent = model.body(body.parent).name
        builder.add_link(body.name, parent=parent, joint=body.joint, placement=placement)
    hand = model.find_frame("hand")
    builder.add_frame("hand", model.body(hand.body).name, hand.offset)
    real = axode.Kinematics(builder.build(), order=0)

    def measure(q):
        real.update(q)
        return real.pose_of("hand")

    samples = [(q, measure(q)) for q in rng.uniform(-2, 2, size=(40, model.nq))]
    # begin calibration
    builder = axode.RobotBuilder("corrected")
    for body in model.bodies[1:]:
        error = "error of " + body.name
        parent = model.body(body.parent).name
        builder.add_link(error, parent=parent, joint=axode.Joint.free(), placement=body.placement)
        builder.add_link(body.name, parent=error, joint=body.joint)
    hand = model.find_frame("hand")
    builder.add_frame("hand", model.body(hand.body).name, hand.offset)
    corrected = builder.build()

    kinematics = axode.Kinematics(corrected, order=0)
    motion = axode.FrameMotion(corrected, "hand", order=0)
    task = axode.TrackingTask(6, corrected.nv, order=0)
    joints = [body for body in corrected.bodies if body.joint.nv == 1]
    errors = np.setdiff1d(range(corrected.nv), [body.v_index for body in joints])
    x = corrected.neutral_configuration()
    for _ in range(5):
        matrices, vectors = [], []
        for q, pose in samples:
            x[[body.q_index for body in joints]] = q
            kinematics.update(x)
            motion.update(kinematics)
            task.clear()
            axode.track_pose(motion, overdot.constant(pose), task)
            matrices.append(task.jacobian[:, errors])
            vectors.append(task.error)
        step = np.zeros(corrected.nv)
        a, b = np.vstack(matrices), np.concatenate(vectors)
        step[errors] = -np.linalg.lstsq(a, b, rcond=1e-6)[0]
        x = corrected.integrate(x, step, 1.0)
    # end
    for q in rng.uniform(-2, 2, size=(20, model.nq)):
        x[[body.q_index for body in joints]] = q
        kinematics.update(x)
        np.testing.assert_allclose(kinematics.pose_of("hand"), measure(q), atol=1e-9)

    # begin calibrated_placement
    parent = kinematics.pose_of("link3")
    placement = axode.inverse(parent) @ kinematics.pose_of("error of link4")
    # end
    drawing = model.body(model.find_frame("link4").body).placement
    np.testing.assert_allclose(placement, drawing, atol=0.02)


def test_equation_of_motion_by_hand():
    # An accepted answer has two mistakes: https://robotics.stackexchange.com/questions/23870
    upper = axode.Inertia.from_center_of_mass(1.5, [0.2, 0, 0], np.diag([0, 0.03, 0.03]))
    lower = axode.Inertia.from_center_of_mass(0.8, [0.15, 0, 0], np.diag([0, 0.01, 0.01]))
    elbow = axode.make_pose([0.4, 0, 0])
    q, v = np.array([0.3, -1.1]), np.array([0.7, 1.9])
    a = 0.04 + 1.5 * 0.2**2 + 0.8 * (0.4**2 + 0.15**2)
    b = 0.8 * 0.4 * 0.15
    c = 0.01 + 0.8 * 0.15**2

    def mass_matrix(q):
        cosine = np.cos(q[1])
        return overdot.array([[a + 2 * b * cosine, c + b * cosine], [c + b * cosine, c]])

    def gravity_torques(q):
        first, second = 9.81 * np.cos(q[0]), 9.81 * np.cos(q[0] + q[1])
        return np.array(
            [(1.5 * 0.2 + 0.8 * 0.4) * first + 0.8 * 0.15 * second, 0.8 * 0.15 * second]
        )

    # begin coriolis_matrix
    def coriolis_matrix(q, v):
        moving = [mass_matrix(overdot.with_derivatives(q, d)) for d in np.eye(len(q))]
        partials = np.array([overdot.derivative(m, 1) for m in moving])  # by q[0], q[1] and so on
        rows = partials @ v
        return 0.5 * (np.tensordot(v, partials, 1) + rows.T - rows)

    # end

    # begin compare_by_hand
    hinge = axode.Joint.revolute([0, -1, 0])  # lifts the x axis
    builder = axode.RobotBuilder("two links")
    builder.add_link("upper", joint=hinge, inertia=upper)
    builder.add_link("lower", parent="upper", joint=hinge, placement=elbow, inertia=lower)
    model = builder.build()
    kinematics = axode.Kinematics(model, order=1)
    dynamics = axode.DynamicMatrices(model)
    kinematics.update(q, v)
    dynamics.update(kinematics)
    right = dynamics.equation_of_motion
    np.testing.assert_allclose(overdot.value(mass_matrix(q)), right.mass_matrix, atol=1e-9)
    np.testing.assert_allclose(coriolis_matrix(q, v) @ v, right.coriolis_matrix @ v, atol=1e-9)
    np.testing.assert_allclose(gravity_torques(q), right.gravity_torques, atol=1e-9)
    # end
    np.testing.assert_allclose(coriolis_matrix(q, v), right.coriolis_matrix, atol=1e-14)
    # Half of dM/dt is not enough: https://robotics.stackexchange.com/questions/114213
    rate = overdot.derivative(mass_matrix(overdot.with_derivatives(q, v)), 1)
    assert np.abs(0.5 * rate @ v - right.coriolis_matrix @ v).max() > 0.05


def test_distances_of_other_shapes():
    mujoco = pytest.importorskip("mujoco", exc_type=ImportError)
    model = axode.load_urdf(ROBOTS / "arm.urdf")
    spec = mujoco.MjSpec()
    for name, size in (("tool", [0.05, 0.02, 0.08]), ("table", [0.3, 0.4, 0.05])):
        body = spec.worldbody.add_body(name=name, mocap=True)
        body.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, size=size)
    shapes = spec.compile()
    data = mujoco.MjData(shapes)
    table = axode.make_pose([0.5, 0.1, 0.1], axode.exp(np.array([0.1, 0.2, 0.3])))
    kinematics = axode.Kinematics(model, order=0)
    hand = axode.FrameMotion(model, "hand", order=0)

    def closest_points(q):
        """The distance of two boxes and their closest points."""
        kinematics.update(q)
        hand.update(kinematics)
        for name, pose in (("tool", hand.pose), ("table", table)):
            i = shapes.body(name).mocapid[0]
            data.mocap_pos[i] = pose[:3, 3]
            data.mocap_quat[i] = axode.quaternion_from_rotation(pose[:3, :3])
        mujoco.mj_kinematics(shapes, data)
        points = np.zeros(6)
        geoms = shapes.geom("tool").id, shapes.geom("table").id
        distance = mujoco.mj_geomDistance(shapes, data, *geoms, 10.0, points)
        return distance, points[:3], points[3:]

    q = np.array([0.1, 0.9, 0.1, 1.4, 0.2, 0.8, 0.0])
    constraints = axode.LinearConstraints(1, model.nv)
    distance, on_hand, on_table = closest_points(q)
    # begin other_shapes
    normal = (on_hand - on_table) / distance  # both points along the axes of the world
    lever = on_hand - hand.pose[:3, 3]
    point_jacobian = hand.jacobian[:3] - axode.skew(lever) @ hand.jacobian[3:]
    gradient = normal @ point_jacobian  # the rate of the distance is gradient @ v
    constraints.clear()
    axode.add_lower_bound(gradient[None], [-10.0 * (distance - 0.02)], constraints)
    # end
    steps = 1e-5 * np.eye(model.nv)
    expected = [(closest_points(q + s)[0] - closest_points(q - s)[0]) / 2e-5 for s in steps]
    np.testing.assert_allclose(gradient, expected, atol=1e-8)


# https://stackoverflow.com/questions/61534159
def test_balance_of_a_pole():
    scipy = pytest.importorskip("scipy")
    cart = axode.Inertia.from_center_of_mass(1.0, np.zeros(3), np.zeros((3, 3)))
    tip = axode.Inertia.from_center_of_mass(0.1, [0, 0, 0.5], np.zeros((3, 3)))
    model = (
        axode.RobotBuilder("cart with a pole")
        .add_link("cart", joint=axode.Joint.prismatic([1, 0, 0]), inertia=cart)
        .add_link("pole", parent="cart", joint=axode.Joint.revolute([0, 1, 0]), inertia=tip)
        .build()
    )
    goal = np.array([0.3, 0.0])  # the pole is upright
    motors, holding_torques = [0], np.zeros(1)
    state_weights, torque_weights = np.diag([100.0, 10.0, 1.0, 1.0]), np.eye(1)
    # begin lqr
    kinematics = axode.Kinematics(model, order=2)
    linearization = axode.Linearization(model)
    system = axode.StateSpace(model.nv)
    zero = np.zeros(model.nv)
    kinematics.update(goal, zero, zero)
    linearization.update(kinematics)
    system.update(linearization)
    a, b = system.state_matrix, system.input_matrix[:, motors]
    p = scipy.linalg.solve_continuous_are(a, b, state_weights, torque_weights)
    gain = np.linalg.solve(torque_weights, b.T @ p)
    # end
    # The textbook formula for masses of 1 kg and 0.1 kg, and a pole of 0.5 m
    np.testing.assert_allclose(a[2:, 1], [-0.1 * 9.81, 1.1 * 9.81 / 0.5], rtol=1e-14)
    np.testing.assert_allclose(b[:, 0], [0, 0, 1, -1 / 0.5], rtol=1e-14)

    q, v = np.array([0.0, 0.4]), np.zeros(2)
    present = axode.Kinematics(model, order=1)
    robot = axode.ForwardDynamics(model)
    for _ in range(1000):
        # begin lqr_cycle
        torques = holding_torques - gain @ np.concatenate([model.difference(goal, q), v])
        # end
        present.update(q, v)
        robot.update(present, np.array([torques[0], 0.0]))
        v = v + 0.005 * robot.acceleration
        q = model.integrate(q, v, 0.005)
    np.testing.assert_allclose(q, goal, atol=1e-4)


def test_swing_up_of_a_pendulum():
    """3 N m lift a pendulum that needs 9.81 N m, and then hold it at the top."""
    scipy = pytest.importorskip("scipy")
    tip = axode.Inertia.from_center_of_mass(1.0, [0, 0, 1.0], np.zeros((3, 3)))
    joint = axode.Joint.revolute([0, 1, 0])
    model = axode.RobotBuilder("pendulum").add_link("rod", joint=joint, inertia=tip).build()
    a, b = np.array([[0.0, 1.0], [9.81, 0.0]]), np.array([[0.0], [1.0]])
    p = scipy.linalg.solve_continuous_are(a, b, np.eye(2), np.eye(1))
    kinematics = axode.Kinematics(model, order=1)
    matrices = axode.DynamicMatrices(model)
    robot = axode.ForwardDynamics(model)
    energy_at_top, factor, max_torque = 9.81, 2.0, 3.0
    q, v = np.array([np.pi]), np.zeros(1)
    largest_torque = 0.0
    for _ in range(4000):
        x = np.array([np.remainder(q[0] + np.pi, 2 * np.pi) - np.pi, v[0]])
        # begin swing_up
        kinematics.update(q, v)
        matrices.update(kinematics)
        mass_matrix = matrices.equation_of_motion.mass_matrix
        potential_energy = overdot.value(matrices.centroidal.potential_energy())
        missing_energy = energy_at_top - (0.5 * v @ mass_matrix @ v + potential_energy)
        torques = np.clip(factor * missing_energy * np.copysign(1.0, v), -max_torque, max_torque)
        # end
        if x @ p @ x < 1.0:
            torques = -b.T @ p @ x
        largest_torque = max(largest_torque, abs(torques[0]))
        robot.update(kinematics, torques)
        v = v + 0.002 * robot.acceleration
        q = q + 0.002 * v
    assert largest_torque <= max_torque
    np.testing.assert_allclose([np.sin(q[0] / 2), v[0]], 0, atol=1e-4)

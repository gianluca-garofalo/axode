"""Tests of the reader for URDF files."""

from pathlib import Path

import numpy as np
import pytest

import axode

GRIPPER = """<?xml version="1.0"?>
<robot name="gripper">
  <link name="palm">
    <inertial> <mass value="2"/> <inertia ixx="1" iyy="1" izz="1"/> </inertial>
  </link>
  <link name="left"/> <link name="right"/> <link name="tip"/>
  <joint name="finger" type="prismatic">
    <parent link="palm"/> <child link="left"/> <origin xyz="0 0 1"/> <axis xyz="0 1 0"/>
    <limit lower="0" upper="0.05" velocity="0.2" effort="30"/>
  </joint>
  <joint name="other_finger" type="prismatic">
    <parent link="palm"/> <child link="right"/> <axis xyz="0 1 0"/> <limit velocity="0.2"/>
    <mimic joint="finger" multiplier="-1"/>
  </joint>
  <joint name="weld" type="fixed">
    <parent link="left"/> <child link="tip"/> <origin xyz="0.1 0 0"/>
  </joint>
</robot>
"""


def test_parse_urdf():
    model = axode.parse_urdf(GRIPPER)
    assert (model.name, model.nv, model.num_bodies) == ("gripper", 1, 3)
    assert model.find_body("palm").inertia.mass == 2
    limits = model.limits
    values = [limits.lower, limits.upper, limits.velocity, limits.effort]
    np.testing.assert_array_equal(values, [[0], [0.05], [0.2], [30]])
    assert model.find_joint("other_finger").mimic.multiplier == -1
    np.testing.assert_array_equal(model.find_frame("tip").offset, axode.make_pose([0.1, 0, 0]))


def test_options():
    model = axode.parse_urdf(
        GRIPPER,
        root_joint=axode.Joint.free(),
        merge_fixed_joints=False,
        ignore_mimic=True,
    )
    assert (model.nv, model.num_bodies) == (8, 4)
    assert model.find_joint("root_joint").name == "palm"
    strange = GRIPPER.replace('izz="1"', 'izz="5"')
    assert axode.parse_urdf(strange).total_mass() == 2
    with pytest.raises(axode.ModelError, match="palm"):
        axode.parse_urdf(strange, root_joint=axode.Joint.free(), require_physical_inertias=True)
    with pytest.raises(TypeError):  # options need names
        axode.parse_urdf(GRIPPER, axode.Joint.free())


def test_load_urdf(tmp_path: Path):
    file = tmp_path / "gripper.urdf"
    file.write_text(GRIPPER)
    for path in (file, str(file)):
        assert axode.load_urdf(path).name == "gripper"
    file.write_text(GRIPPER.replace('<child link="right"/>', ""))
    with pytest.raises(axode.ModelError, match="gripper.urdf, line 11: .*other_finger"):
        axode.load_urdf(file)
    with pytest.raises(axode.ModelError, match="nothing.urdf"):
        axode.load_urdf(tmp_path / "nothing.urdf")

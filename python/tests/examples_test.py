"""Runs the examples, which check their own results."""

import pathlib
import runpy

import pytest

EXAMPLES = pathlib.Path(__file__).parents[2] / "examples" / "python"


def test_robot_arm():
    runpy.run_path(str(EXAMPLES / "robot_arm.py"), run_name="__main__")


def test_compliant_arm(monkeypatch):
    pytest.importorskip("mujoco", exc_type=ImportError)
    monkeypatch.setattr("sys.argv", ["compliant_arm.py"])
    runpy.run_path(str(EXAMPLES / "compliant_arm.py"), run_name="__main__")

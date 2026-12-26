"""Checks that nothing stays in memory which nobody needs any more."""

import pathlib
import subprocess
import sys

PROGRAM = """
import sys

import pytest

from overdot import _overdot

_overdot._report_leaks()  # at the end of the program, also those of axode
sys.exit(pytest.main(sys.argv[1:]))
"""


def test_all_other_tests_without_leaks():
    options = ["-q", "-p", "no:cacheprovider", f"--ignore={__file__}"]
    folder = pathlib.Path(__file__).parent
    result = subprocess.run(
        [sys.executable, "-c", PROGRAM, *options, str(folder)], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stdout
    assert "leaked" not in result.stderr

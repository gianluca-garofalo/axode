"""Runs the examples of the documentation, and checks its other code, its links and type hints."""

import ast
import importlib.util
import pathlib
import re
import textwrap

import numpy as np
import pytest

import axode
import overdot

ROOT = pathlib.Path(__file__).parents[2]


def run_examples(file, **names):
    """Runs all Python code of a Markdown file, block after block, as a single program.

    The program can use the given names. Returns all names that exist at the end, so that a test can
    go on with them.
    """
    text = file.read_text(encoding="utf-8")
    blocks = list(re.finditer(r"^```python\n(.*?)^```$", text, re.MULTILINE | re.DOTALL))
    assert blocks, f"there are no examples in {file}"
    for block in blocks:
        lines_before = text.count("\n", 0, block.start(1))  # messages contain the right number then
        exec(compile("\n" * lines_before + block[1], str(file), "exec"), names)
    return names


@pytest.fixture(autouse=True)
def folder_with_robots(monkeypatch):
    monkeypatch.chdir(ROOT / "examples" / "robots")


def test_readme_of_the_repository():
    names = run_examples(ROOT / "README.md", q=np.full(7, 0.5), v=np.zeros(7))
    assert names["torques"].shape == (7,)


def test_readme_of_the_package():
    names = run_examples(ROOT / "python" / "README.md")
    model, q = names["model"], np.full(7, 0.5)
    assert names["torques"].shape == (7,)
    # If the hand already is where it should be, the torques only support the weight of the arm
    kinematics = axode.Kinematics(model, order=0)
    kinematics.update(q)
    goal = overdot.constant(kinematics.pose_of("hand"))
    torques = names["compute_torques"](q, np.zeros(7), goal)
    gravity = names["dynamics"].equation_of_motion.gravity_torques
    np.testing.assert_allclose(torques, gravity, atol=1e-10)


def test_notes_about_python():
    names = run_examples(ROOT / "docs" / "python.md")
    angle, rate = 0.3 * np.sin(1), 0.6 * np.cos(1)
    np.testing.assert_allclose(
        overdot.value(names["tip"]), [0.4 * np.cos(angle), 0.4 * np.sin(angle), angle + 0.2]
    )
    np.testing.assert_allclose(
        names["velocity"], [-0.4 * rate * np.sin(angle), 0.4 * rate * np.cos(angle), rate]
    )

    model = axode.load_urdf("arm.urdf")
    lower, upper = model.limits.lower, model.limits.upper
    generator = np.random.default_rng(3)
    kinematics = axode.Kinematics(model, order=0)
    num_found = 0
    for _ in range(20):
        kinematics.update(generator.uniform(lower, upper))
        goal = kinematics.pose_of("hand")
        q = names["find_configuration"](model, "hand", goal, (lower + upper) / 2)
        if q is None:
            continue
        num_found += 1
        kinematics.update(q)
        np.testing.assert_allclose(kinematics.pose_of("hand"), goal, atol=2e-9)
        assert np.all((lower <= q) & (q <= upper))
    assert num_found >= 15


def test_type_hints():
    # A default value like "Joint.fixed()" in a signature became "import Joint", so that editors and
    # type checkers did not know this class
    hints = pathlib.Path(axode.__file__).with_name("_axode.pyi").read_text(encoding="utf-8")
    imports = [node for node in ast.walk(ast.parse(hints)) if isinstance(node, ast.Import)]
    names = [alias.name for node in imports for alias in node.names]
    assert "numpy" in names
    assert [name for name in names if importlib.util.find_spec(name) is None] == []
    # Names of C++ types got into signatures elsewhere:
    # https://github.com/RobotLocomotion/drake/pull/22450
    assert "::" not in re.sub(r'""".*?"""', "", hints, flags=re.DOTALL)


def test_code_is_a_part_of_a_test():
    """In a test, the code that a page shows is between lines such as `begin name` and `end`."""
    shown = blocks_of("README.md", "cpp") | blocks_of("docs/questions.md", "cpp|python")
    tested = set()
    for file in [*ROOT.glob("tests/questions/*_test.cc"), ROOT / "python/tests/questions_test.py"]:
        code = r"^ *(?://|#) begin \w+\n(.*?)^ *(?://|#) end$"
        text = file.read_text(encoding="utf-8")
        tested |= {textwrap.dedent(part).strip() for part in re.findall(code, text, re.M | re.S)}
    assert shown == tested


def blocks_of(page, languages):
    """The blocks of code of a Markdown file."""
    text = (ROOT / page).read_text(encoding="utf-8")
    blocks = re.findall(rf"^```(?:{languages})\n(.*?)^```$", text, re.M | re.S)
    return {block.strip() for block in blocks}


def test_links_lead_somewhere():
    """Links to other files of the repository, and to the headings of a page."""
    pages = [*ROOT.glob("*.md"), *ROOT.glob("*/*.md"), *ROOT.glob("docs/*/*.md")]
    for page in pages:
        for link in re.findall(r"\]\((?!https:)([^)\s]+)\)", page.read_text(encoding="utf-8")):
            name, _, heading = link.partition("#")
            target = page.parent / name if name else page
            assert target.exists(), f"{link} in {page}"
            assert not heading or heading in headings_of(target), f"{link} in {page}"


def headings_of(page):
    """The names of the headings of a Markdown file in a link."""
    text = re.sub(r"^```.*?^```$", "", page.read_text(encoding="utf-8"), flags=re.M | re.S)
    headings = re.findall(r"^#+ (.+)$", text, re.M)
    return {re.sub(r"[^\w\- ]", "", heading).lower().replace(" ", "-") for heading in headings}

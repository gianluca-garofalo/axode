# Contributing

Please report errors and ideas in the
[issues](https://github.com/gianluca-garofalo/axode/issues). Changes are welcome as pull requests. Before you
start a large one, please ask in an issue.

## Building and testing

```bash
sudo apt install cmake ninja-build libeigen3-dev libgtest-dev libtinyxml2-dev  # Ubuntu 24.04
cmake --preset dev && cmake --build --preset dev && ctest --preset dev
```

This takes about ten minutes on four cores, and up to 4 GB of memory per core. The preset `dev`
turns warnings into errors, and [CMakePresets.json](CMakePresets.json) contains others, for example
for Clang. CMake downloads Overdot and Knotwise if they are not installed. To use folders on your
computer instead, set `FETCHCONTENT_SOURCE_DIR_OVERDOT` and `FETCHCONTENT_SOURCE_DIR_KNOTWISE`.

GitHub runs the tests on Linux for every pull request. To find out whether they work on macOS or
Windows as well, start the workflow `ci` by hand on the page "Actions".

The package for Python is in the folder [python](python). In a
[virtual environment](https://docs.python.org/3/library/venv.html), this command builds and tests it:

```bash
pip install ../overdot . pytest && pytest python
```

Here, a copy of the repository of Overdot is in the folder next to this one.
[docs/python.md](docs/python.md) tells more.

## Style

- Names follow the
  [C++ style guide of Google](https://google.github.io/styleguide/cppguide.html#Naming).
- `clang-format -i <files>` formats the code, and `ruff format` the code in Python. GitHub checks it
  with the versions 18 and 0.17.8.
- Every function has a comment that says what it does, and a test.

## Publishing a version

1. Replace the old number of Axode where `git grep -F <old number>` shows it, but not in
   `CHANGELOG.md`. The numbers of Overdot and Knotwise only change if Axode needs a new version of
   them, which has to be published first. That of Overdot is in `CMakeLists.txt`
   (`AXODE_OVERDOT_VERSION`), `pyproject.toml`, `conanfile.py`, `packaging/conda/recipe.yaml`,
   `zephyr/west.yml`, `.github/workflows/ci.yml`, `docs/installation.md` and `python/README.md`, and
   that of Knotwise in `examples/CMakeLists.txt`.
2. Add a section `## <new number>` to `CHANGELOG.md`. It becomes the text of the release.
3. Push these changes, and wait until the workflow `ci` has succeeded.
4. Push a tag. It starts the workflow `release`, which tests everything again and then publishes the
   release:

   ```bash
   git tag --annotate v<new number> --message "Version <new number>"
   git push origin v<new number>
   ```

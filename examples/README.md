# Running the examples

The [README of the repository](../README.md#examples) tells what each program shows. All of them check
their results, so they also belong to the tests.

This folder is a project of its own, which uses Axode after its
[installation](../docs/installation.md):

```bash
cmake -S examples -B build/examples -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH=<folder of the installation>
cmake --build build/examples
build/examples/example_robot_arm
```

It downloads [Knotwise](https://github.com/gianluca-garofalo/knotwise), which provides the motions of two examples,
unless it is installed.

## With MuJoCo, Ruckig and DAQP

| Program | Needs |
|---|---|
| `compliant_arm` | [MuJoCo](https://mujoco.org) 3.17 or newer |
| `online_trajectory` | [Ruckig](https://github.com/pantor/ruckig) |
| `whole_body_control` | MuJoCo and [DAQP](https://github.com/darnstrom/daqp) |

A program is left out if something is missing, and CMake tells what it is. The packages of
[conda-forge](https://conda-forge.org) contain all that the examples and Axode need, except for Ruckig
and DAQP, which have to be built:

```bash
conda env create --file examples/environment.yml && conda activate axode-examples

git clone --depth 1 --branch v0.19.4 https://github.com/pantor/ruckig.git build/ruckig
cmake -S build/ruckig -B build/ruckig/build -DCMAKE_BUILD_TYPE=Release \
  -DBUILD_CLOUD_CLIENT=OFF -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF
cmake --build build/ruckig/build && cmake --install build/ruckig/build --prefix "$CONDA_PREFIX"

git clone --depth 1 --branch v0.12.1 https://github.com/darnstrom/daqp.git build/daqp
cmake -S build/daqp -B build/daqp/build -DCMAKE_BUILD_TYPE=Release
cmake --build build/daqp/build && cmake --install build/daqp/build --prefix "$CONDA_PREFIX"
```

The programs with MuJoCo open a window if they are started with the argument `--show`. The left mouse
button turns the view, and the right one changes the distance.

## With Python

The folder [python](python) contains `robot_arm` and `compliant_arm` as programs in Python. After the
[installation](../python/README.md#installation) of the package, call:

```bash
python examples/python/robot_arm.py
```

`compliant_arm.py` also needs `pip install mujoco`. With `--show`, it opens a window.

## With Zephyr

The program in [zephyr](zephyr) is an application of the real-time operating system
[Zephyr](https://zephyrproject.org). An emulator takes the place of the microcontroller. On Ubuntu
24.04, make an empty folder, put this repository into it under the name `axode`, and call there:

```bash
sudo apt install --no-install-recommends git cmake ninja-build gperf device-tree-compiler \
  python3-venv wget xz-utils file make qemu-system-arm
python3 -m venv .venv && source .venv/bin/activate && pip install west

west init -l --mf examples/zephyr/west.yml axode && west update
west packages pip --install
west sdk install --gnu-toolchains arm-zephyr-eabi

west build -b mps3/corstone300/an547 axode/examples/zephyr
west build -t run
```

The last command shows the output of the program, which ends with `SUCCESS`. Ctrl+A and then X end the
emulator. If you already have a workspace of Zephyr, see
[docs/installation.md](../docs/installation.md#zephyr). The notes on
[real-time control](../docs/real_time.md#zephyr) explain the settings in [prj.conf](zephyr/prj.conf)
and what is special on a real microcontroller.

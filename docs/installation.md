# Installation

No package registry contains Axode yet. Every way therefore starts with a copy of this repository, and
the commands run in its folder, unless something else is said. They were tried on Ubuntu 24.04 with an
x86-64 processor.

| You use | Read |
|---|---|
| only CMake | [CMake](#cmake) |
| a workspace of ROS 2 | [ROS 2](#ros-2) |
| conda or mamba | [conda](#conda) |
| the package manager of the system | [Debian and Ubuntu](#debian-and-ubuntu) |
| Conan or vcpkg | [Conan](#conan), [vcpkg](#vcpkg) |
| the real-time operating system Zephyr | [Zephyr](#zephyr) |
| Python | [the README of the package](../python/README.md#installation) |

A program always finds an installed Axode in the same way:

```cmake
find_package(axode REQUIRED COMPONENTS urdf control)
target_link_libraries(my_program PRIVATE axode::urdf axode::control)
```

Axode needs [Overdot](https://github.com/gianluca-garofalo/overdot), whose repository contains the same kinds of
packages. Some of the following ways need a copy of it in the folder next to this one:

```bash
git clone --branch v0.4.0 https://github.com/gianluca-garofalo/overdot.git ../overdot
```

## CMake

A project can download Axode by itself, without an installation:

```cmake
include(FetchContent)
FetchContent_Declare(
  axode
  GIT_REPOSITORY https://github.com/gianluca-garofalo/axode.git
  GIT_TAG v0.4.0)
FetchContent_MakeAvailable(axode)
```

This also downloads Overdot, unless it is installed. `add_subdirectory(third_party/axode)` does the same
for a copy of the repository in your project.

To install Axode for several projects:

```bash
cmake -S . -B build/install
cmake --build build/install
cmake --install build/install --prefix ~/libraries
```

Projects find it with `-DCMAKE_PREFIX_PATH=$HOME/libraries`. If Overdot was not installed before, it was
downloaded, and is installed as well.

A program that is built without CMake needs C++20 and the folder of headers of every part that it uses, and
of those that they need: `include/axode-spatial`, `include/axode-mechanics` and so on. In return, a missing
part is noticed at once. On Windows, it also needs the options `/utf-8` and `/bigobj` for the compiler of
Visual Studio, or `-Wa,-mbig-obj` for MinGW-w64. Before version 14.2, GCC for Windows also needs
`-fno-ipa-ra`, because it can silently produce
[wrong code](https://gcc.gnu.org/bugzilla/show_bug.cgi?id=115049) without it.

| Option | Effect |
|---|---|
| `-DAXODE_BUILD_URDF=OFF` | leaves out the import of URDF files, which needs TinyXML-2 |
| `-DBUILD_SHARED_LIBS=ON` | makes shared libraries |
| `-DFETCHCONTENT_SOURCE_DIR_OVERDOT=<folder>` | takes Overdot from this folder and downloads nothing |
| `-DAXODE_INSTALL=ON` | installs Axode together with a project that contains it. If this project adds Overdot by itself, it also needs `-DOVERDOT_INSTALL=ON` |

| `-DAXODE_INSTALL=ON` | installs Axode together with a project that contains it. If this project adds Overdot by itself, it also needs `-DOVERDOT_INSTALL=ON` |
## ROS 2

Copy this repository and the one of Overdot into the folder `src` of a workspace. The commands run in
the folder of the workspace.

```bash
rosdep install --from-paths src --ignore-src
colcon build --packages-up-to axode
```

The package of your program needs `<depend>axode</depend>` in its `package.xml`, and the two lines from
above in its `CMakeLists.txt`.

## conda

[rattler-build](https://rattler-build.prefix.dev) makes the packages. conda-forge contains it.

```bash
rattler-build build --recipe ../overdot/packaging/conda --channel conda-forge --output-dir build/conda
rattler-build build --recipe packaging/conda --channel ./build/conda --channel conda-forge \
  --output-dir build/conda
conda create -n robots -c ./build/conda -c conda-forge axode cmake ninja cxx-compiler
```

## Debian and Ubuntu

Make and install the package of Overdot first, as its README shows.

```bash
sudo apt install cmake g++ libeigen3-dev libtinyxml2-dev
cmake -S . -B build/debian -DCMAKE_INSTALL_PREFIX=/usr
cmake --build build/debian
(cd build/debian && cpack)
sudo apt install ./build/debian/libaxode-dev*.deb
```

The package fits the release of Debian or Ubuntu on which it was made.

## Conan

```bash
conan create ../overdot -s compiler.cppstd=20 --build missing
conan create . -s compiler.cppstd=20 --build missing
```

A project requires `axode/0.4.0` in its `conanfile.txt`, and installs it with
`conan install . -s compiler.cppstd=20 --build missing`. The option `-o "axode/*:urdf=False"` leaves out
the import of URDF files.

## vcpkg

```bash
vcpkg install "axode[urdf]" --overlay-ports=packaging/vcpkg \
  --overlay-ports=../overdot/packaging/vcpkg
```

`axode` instead of `axode[urdf]` leaves out the import of URDF files. vcpkg does not notice when the
files of these repositories change: remove the packages first, and add `--binarysource=clear`.

## Zephyr

Zephyr can use this repository as a module. Add it to the projects in the `west.yml` of your workspace,
and call `west update`:

```yaml
    - name: axode
      url: https://github.com/gianluca-garofalo/axode
      revision: v0.4.0
      path: modules/lib/axode
      import: zephyr/west.yml  # adds Overdot, Eigen and TinyXML-2
```

An application needs these lines in its `prj.conf`:

```
CONFIG_CPP=y
CONFIG_STD_CPP20=y
CONFIG_REQUIRES_FULL_LIBCPP=y
CONFIG_AXODE=y
CONFIG_MAIN_STACK_SIZE=16384
```

The last line is for programs that make the model of the robot in `main`. By default, `main` only has
1 kB of stack, and the program would stop with a fault. 16 kB are enough for models of any size, and for
the calculations of the example. In its `CMakeLists.txt`, the application names the parts that it uses:

```cmake
target_link_libraries(app PRIVATE axode::robot axode::control)
```

`CONFIG_AXODE_URDF=y` adds `axode::urdf`. The application [zephyr](../examples/zephyr) is complete, and
[examples/README.md](../examples/README.md#with-zephyr) shows how to run it without a microcontroller.
The notes on [real-time control](real_time.md#zephyr) tell which processors and settings fit.

## Same compiler options for Axode and the program

Axode contains compiled code, which has to store the matrices of Eigen in the same way as the program.
This depends on the version of Eigen, on compiler options like `-march=native`, `-mavx2` or
`-fsanitize=address`, and on macros like `EIGEN_DEFAULT_TO_ROW_MAJOR`. If they differ, the linker does
not find the function `CompileYourProgramWithTheSameEigenAndCompilerFlagsAsAxode`.

If a project downloads Axode or contains it, options in `CMAKE_CXX_FLAGS` apply to both, but those of a
single target do not. The packages for conda, Debian, Conan and vcpkg make sure that the version of Eigen
is the same. If a program needs one of the options, compile Axode with it as well:

- CMake and Debian packages: `-DCMAKE_CXX_FLAGS=-march=native`
- ROS 2: `colcon build --cmake-args -DCMAKE_CXX_FLAGS=-march=native`
- Conan: `conan install` as above, with `-c 'tools.build:cxxflags=["-march=native"]'`
- conda and vcpkg: let the project download Axode, see [CMake](#cmake)

Do not use `-ffast-math` or `-Ofast` without `-fno-finite-math-only` behind it. The compiler would assume
that no number is infinite or NaN. But limits that do not exist are infinite, so that `LimitMotion`, for
example, makes constraints that no velocity satisfies.

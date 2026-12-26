import os
import re

from conan import ConanFile
from conan.tools.build import check_min_cppstd
from conan.tools.cmake import CMake, CMakeDeps, CMakeToolchain, cmake_layout
from conan.tools.files import copy, load


class Axode(ConanFile):
    name = "axode"
    description = "Kinematics, dynamics and control of robots"
    license = "BSD-2-Clause"
    author = "Gianluca Garofalo"
    url = "https://github.com/gianluca-garofalo/axode"
    package_type = "library"
    settings = "os", "arch", "compiler", "build_type"
    options = {"shared": [True, False], "urdf": [True, False]}
    default_options = {"shared": False, "urdf": True}
    exports_sources = (
        "CMakeLists.txt",
        "LICENSE",
        "cmake/*",
        "spatial/*",
        "mechanics/*",
        "robot/*",
        "urdf/*",
        "control/*",
    )

    def set_version(self):
        text = load(self, os.path.join(self.recipe_folder, "CMakeLists.txt"))
        self.version = re.search(r"project\([^)]*VERSION ([\d.]+)", text)[1]

    def layout(self):
        cmake_layout(self)

    def requirements(self):
        self.requires("eigen/[>=3.4 <6]", transitive_headers=True)
        self.requires("overdot/[>=0.4.0 <0.5]", transitive_headers=True)
        if self.options.urdf:
            self.requires("tinyxml2/[>=10 <12]")

    def validate(self):
        check_min_cppstd(self, 20)

    def package_id(self):
        # Options like -march=native change the binary. A program only links
        # with one that was compiled with the same options.
        flags = self.conf.get("tools.build:cxxflags")
        if flags:
            self.info.conf.define("tools.build:cxxflags", flags)

    def generate(self):
        toolchain = CMakeToolchain(self)
        toolchain.cache_variables["AXODE_BUILD_URDF"] = bool(self.options.urdf)
        toolchain.generate()
        CMakeDeps(self).generate()

    def build(self):
        cmake = CMake(self)
        cmake.configure()
        cmake.build()

    def package(self):
        copy(self, "LICENSE", self.source_folder, os.path.join(self.package_folder, "licenses"))
        CMake(self).install()

    def package_info(self):
        # Programs find the CMake files that the library installs
        self.cpp_info.builddirs = [os.path.join("lib", "cmake", "axode")]
        self.cpp_info.set_property("cmake_find_mode", "none")

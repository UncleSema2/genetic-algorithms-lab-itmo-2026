"""Build the CVRP extension, including MinGW on Windows."""

import os
import shlex
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pybind11
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup


class CVRPBuild(build_ext):
    def build_extension(self, ext):
        # Stock Windows Python can link directly to its DLL with MinGW.
        requested = os.environ.get("CXX")
        compiler = shlex.split(requested, posix=False) if requested else []
        if not compiler and sys.platform == "win32" and shutil.which("g++"):
            compiler = [shutil.which("g++")]
        if (
            sys.platform != "win32"
            or not compiler
            or "g++" not in Path(compiler[0]).name
        ):
            return super().build_extension(ext)
        output = Path(self.get_ext_fullpath(ext.name)).resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        python_dll = (
            Path(sys.base_prefix)
            / f"python{sys.version_info.major}{sys.version_info.minor}.dll"
        )
        if not python_dll.exists():
            raise RuntimeError(f"Cannot find Python import DLL: {python_dll}")
        command = compiler + [
            "-shared",
            "-O2",
            "-DNDEBUG",
            "-std=c++17",
            "-static",
            "-static-libgcc",
            "-static-libstdc++",
            "-I" + pybind11.get_include(),
            "-I" + sysconfig.get_path("include"),
            *[str(Path(source).resolve()) for source in ext.sources],
            str(python_dll),
            "-o",
            str(output),
        ]
        self.announce("Building CVRP with MinGW", level=2)
        subprocess.run(command, check=True)


extensions = (
    []
    if os.environ.get("CVRP_SKIP_CPP") == "1"
    else [
        Pybind11Extension(
            "CVRP._cvrp_cpp",
            ["CVRP/cpp/cvrp.cpp"],
            cxx_std=17,
            optional=True,
        )
    ]
)
setup(ext_modules=extensions, cmdclass={"build_ext": CVRPBuild})

import sys
import os
from setuptools import setup
from pathlib import Path
import sysconfig

from pybind11.setup_helpers import Pybind11Extension

__version__ = "2.1.1"


if (sys.platform[:6] == "darwin"
        and (sysconfig.get_config_var("CC") == "clang"
                or os.environ.get("CC", "") == "clang")):
    # Apple Clang accepts OpenMP through the preprocessor driver flag, but
    # does not automatically link the OpenMP runtime.
    compiler_args = ["-Xpreprocessor", "-fopenmp"]
    linker_args = ["-lomp"]
else:
    compiler_args = []
    linker_args = []

# -ffast-math lets the compiler assume finite values: NaN checks in the code test the bits.
compiler_args += ["-O3", "-ffast-math", "-pedantic"]
if sys.platform[:6] != "darwin":
    compiler_args += ["-fopenmp"]
    linker_args += ["-fopenmp"]

ext_modules = [
    Pybind11Extension(
        "pylevin",
        ["src/pylevin.cpp", "src/pybind11_interface.cpp"],
        cxx_std=20,
        include_dirs=["src"],
        libraries=["m", "gsl", "gslcblas"],
        extra_compile_args=compiler_args,
        extra_link_args=linker_args
        ),
]

this_directory = Path(__file__).parent
long_description = (this_directory / "README.md").read_text()


setup(
    name="pylevin",
    version=__version__,
    author="Robert Reischke",
    author_email="reischke@posteo.net",
    url="https://github.com/rreischke/levin_bessel",
    description="Implementing the Levin method to calculate integrals over product of up to three Bessel functions",
    long_description=long_description,
    long_description_content_type='text/markdown',
    license_files=["LICENSE.txt"],
    install_requires=["numpy"],
    python_requires=">=3.8",
    ext_modules=ext_modules,
    zip_safe=False,
    headers=['src/pylevin.h'],
)

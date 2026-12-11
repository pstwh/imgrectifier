import sys

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


class OptionalBuildExt(build_ext):
    def build_extension(self, extension):
        try:
            super().build_extension(extension)
        except Exception as error:
            print(f"imgrectifier: native extension not built ({error}); falling back to NumPy/Pillow", file=sys.stderr)


openmp = [] if sys.platform == "darwin" else (["/openmp"] if sys.platform == "win32" else ["-fopenmp"])
native = Extension(
    "imgrectifier._native",
    sources=["src/imgrectifier/_native.c"],
    extra_compile_args=(["/O2"] if sys.platform == "win32" else ["-O3", "-ffp-contract=off"]) + openmp,
    extra_link_args=[] if sys.platform == "win32" else openmp,
)

setup(ext_modules=[native], cmdclass={"build_ext": OptionalBuildExt})

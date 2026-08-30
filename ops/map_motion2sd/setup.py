from setuptools import setup
from pybind11.setup_helpers import Pybind11Extension, build_ext


setup(
    name="rosettasim-map-motion2sd",
    ext_modules=[
        Pybind11Extension(
            "map_motion2sd_cpp",
            ["map_motion2sd.cpp"],
            extra_compile_args=["-O3"],
        )
    ],
    cmdclass={"build_ext": build_ext},
)

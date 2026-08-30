from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension
import os
# python setup.py build_ext --inplace
# name is the importable package produced by the extension build.
setup(
    name='nms_cpp',
    ext_modules=[
        CppExtension(
            name='nms_cpp',
            sources=['nms.cpp'],
            # Add platform-specific or OpenMP compiler flags here if needed.
            # extra_compile_args=['-O3'] 
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)

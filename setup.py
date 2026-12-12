import pybind11
from setuptools import Extension, setup

NAMES = ("pauli", "resynth", "pcdc", "hypergraph")

setup(
    name="gto",
    version="1.0.0",
    description="Global T-count optimization of Clifford+T circuits with Pauli commutation don't-cares",
    url="https://github.com/Nozidoali/GTO",
    license="MIT",
    python_requires=">=3.9",
    packages=["gto"],
    install_requires=["numpy"],
    entry_points={"console_scripts": ["gto=gto.__main__:main"]},
    ext_modules=[Extension(
        "gto._core",
        sources=[f"gto/src/{name}.cpp" for name in NAMES + ("bindings",)],
        depends=[f"gto/include/{name}.hpp" for name in NAMES],
        include_dirs=["gto/include", pybind11.get_include()],
        extra_compile_args=["-O3", "-std=c++17", "-fopenmp"],
        extra_link_args=["-fopenmp"],
        language="c++",
    )],
)
